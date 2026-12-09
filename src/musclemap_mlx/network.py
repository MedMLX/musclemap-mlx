"""Native MLX implementation of the MuscleMap v1.4 2D MONAI UNet."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from medmlx_core.errors import MissingDependencyError
from medmlx_core.typing import MetalKernel, MlxRuntime

from musclemap_mlx.config import (
    INSTANCE_NORM_EPS,
    LEAKY_SLOPE,
    ModelSpec,
    ParameterInventory,
)
from musclemap_mlx.winograd import WinogradConv, uses_winograd

if TYPE_CHECKING:
    from mlx.core import array

type Precision = Literal["source-fp32", "fast-fp16"]
_TOP_PADDED_CHANNELS = 128


def _instnorm_source(*, with_residual: bool = False, statistics_only: bool = False) -> str:
    """Bias, instance normalization and LeakyReLU of ``(N, H, W, C)`` in one kernel.

    ``with_residual`` adds a residual after the activation. ``statistics_only`` stops
    before the write pass and stores each channel's bias, shift, mean and reciprocal
    standard deviation as float32 ``(N, C, 4)``; ``normalize`` in ``winograd.py``
    turns a stored value and these four numbers into the value this kernel writes.
    """
    res_decl = (
        "const device vec<T, 4>* res4 = (const device vec<T, 4>*)(res + (size_t)n * HW * C);"
        if with_residual
        else ""
    )
    res_add = "v += float4(res4[hw * C4 + c4]);" if with_residual else ""
    if statistics_only:
        write = """
    if (valid && ty == 0) {
        float4 inv_std = sh[0][tx];
        device float4* stat = (device float4*)out + ((size_t)n * C + (size_t)c4 * 4);
        stat[0] = float4(b4.x, shift.x, mean_rel.x, inv_std.x);
        stat[1] = float4(b4.y, shift.y, mean_rel.y, inv_std.y);
        stat[2] = float4(b4.z, shift.z, mean_rel.z, inv_std.z);
        stat[3] = float4(b4.w, shift.w, mean_rel.w, inv_std.w);
    }
"""
    else:
        write = f"""
    device vec<T, 4>* out4 = (device vec<T, 4>*)(out + (size_t)n * HW * C);
    if (valid) {{
        float4 inv_std = sh[0][tx];
        for (uint hw = ty; hw < HW; hw += 32) {{
            float4 v = ((float4(in4[hw * C4 + c4]) + b4) - shift) - mean_rel;
            v *= inv_std;
            v = select(v * {LEAKY_SLOPE}f, v, v >= 0.0f);
            {res_add}
            out4[hw * C4 + c4] = vec<T, 4>(v);
        }}
    }}
"""
    return f"""
    uint c4 = thread_position_in_grid.x;
    uint n = thread_position_in_grid.z;
    uint tx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint C = inp_shape[3];
    uint C4 = C >> 2;
    bool valid = (c4 < C4);
    uint HW = inp_shape[1] * inp_shape[2];

    const device vec<T, 4>* in4 = (const device vec<T, 4>*)(inp + (size_t)n * HW * C);
    const device vec<T, 4>* b4_ptr = (const device vec<T, 4>*)bias;
    {res_decl}

    float4 b4 = valid ? float4(b4_ptr[c4]) : float4(0.0f);
    float4 shift = valid ? (float4(in4[c4]) + b4) : float4(0.0f);
    float4 s = float4(0.0f);
    if (valid) {{
        for (uint hw = ty; hw < HW; hw += 32) {{
            s += (float4(in4[hw * C4 + c4]) + b4) - shift;
        }}
    }}

    threadgroup float4 sh[32][16];
    sh[ty][tx] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16; stride > 0; stride >>= 1) {{
        if (ty < stride) {{
            sh[ty][tx] += sh[ty + stride][tx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    float inv_hw = 1.0f / (float)HW;
    if (ty == 0) {{
        sh[0][tx] *= inv_hw;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 mean_rel = sh[0][tx];
    float4 ss = float4(0.0f);
    if (valid) {{
        for (uint hw = ty; hw < HW; hw += 32) {{
            float4 d = ((float4(in4[hw * C4 + c4]) + b4) - shift) - mean_rel;
            ss += d * d;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[ty][tx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16; stride > 0; stride >>= 1) {{
        if (ty < stride) {{
            sh[ty][tx] += sh[ty + stride][tx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (ty == 0) {{
        sh[0][tx] = rsqrt(sh[0][tx] * inv_hw + {INSTANCE_NORM_EPS}f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{write}"""


_INSTNORM_LEAKY_BIAS_SOURCE = _instnorm_source()
_INSTNORM_LEAKY_BIAS_RES_SOURCE = _instnorm_source(with_residual=True)
_INSTNORM_STATISTICS_SOURCE = _instnorm_source(statistics_only=True)

_COL2IM_S2_SOURCE = """
    uint c4 = thread_position_in_grid.x;
    uint ox = thread_position_in_grid.y;
    uint n_oy = thread_position_in_grid.z;
    uint N = cols_shape[0];
    uint H_in = cols_shape[1];
    uint W_in = cols_shape[2];
    uint C_out = cols_shape[3] / 9u;
    uint C4 = C_out >> 2;
    uint OH = H_in * 2u;
    uint OW = W_in * 2u;
    uint n = n_oy / OH;
    uint oy = n_oy % OH;
    if (c4 >= C4 || ox >= OW || n >= N) return;

    uint py = oy & 1u;
    uint px = ox & 1u;
    uint iy = oy >> 1;
    uint ix = ox >> 1;
    const device vec<T, 4>* in4 = (const device vec<T, 4>*)cols;
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;
    uint stride_pix = 9u * C4;

    float4 acc = float4(0.0f);
    if (py == 0u && px == 0u) {
        size_t idx = (((size_t)n * H_in + iy) * W_in + ix) * stride_pix + 4u * C4 + c4;
        acc = float4(in4[idx]);
    } else if (py == 0u && px == 1u) {
        size_t idx0 = (((size_t)n * H_in + iy) * W_in + ix) * stride_pix + 5u * C4 + c4;
        acc = float4(in4[idx0]);
        if (ix + 1u < W_in) {
            size_t idx1 = (((size_t)n * H_in + iy) * W_in + (ix + 1u)) * stride_pix + 3u * C4 + c4;
            acc += float4(in4[idx1]);
        }
    } else if (py == 1u && px == 0u) {
        size_t idx0 = (((size_t)n * H_in + iy) * W_in + ix) * stride_pix + 7u * C4 + c4;
        acc = float4(in4[idx0]);
        if (iy + 1u < H_in) {
            size_t idx1 = (((size_t)n * H_in + (iy + 1u)) * W_in + ix) * stride_pix + 1u * C4 + c4;
            acc += float4(in4[idx1]);
        }
    } else {
        size_t idx0 = (((size_t)n * H_in + iy) * W_in + ix) * stride_pix + 8u * C4 + c4;
        acc = float4(in4[idx0]);
        if (ix + 1u < W_in) {
            size_t idx1 = (((size_t)n * H_in + iy) * W_in + (ix + 1u)) * stride_pix + 6u * C4 + c4;
            acc += float4(in4[idx1]);
        }
        if (iy + 1u < H_in) {
            size_t idx2 = (((size_t)n * H_in + (iy + 1u)) * W_in + ix) * stride_pix + 2u * C4 + c4;
            acc += float4(in4[idx2]);
        }
        if (iy + 1u < H_in && ix + 1u < W_in) {
            size_t idx3 =
                (((size_t)n * H_in + (iy + 1u)) * W_in + (ix + 1u)) * stride_pix + c4;
            acc += float4(in4[idx3]);
        }
    }
    size_t out_idx = (((size_t)n * OH + oy) * OW + ox) * C4 + c4;
    out4[out_idx] = vec<T, 4>(acc);
"""


class MuscleMapUNet:
    """MONAI ``UNet`` with instance norm, LeakyReLU, residuals and 114 outputs.

    Activations are channel-last inside ``_forward_nhwc_padded``; ``__call__``
    accepts and returns channel-first ``(N, 1, H, W)`` / ``(N, 114, H, W)``
    float32 arrays, matching ``monai.networks.nets.UNet``, while
    :meth:`forward_nhwc` and :meth:`forward_nhwc_padded` keep channel-last layout
    for Metal sliding-window accumulation.

    The top 114-channel decoder stage is zero-padded to 128 channels in
    :meth:`_prepare` so MLX dispatches aligned implicit-GEMM kernels and the
    fused vec4 Metal instance-norm kernel; outputs keep the 128 padded width
    through sliding-window blending or slice back to 114 on request.
    The graph runs on the MLX Metal device selected by ``mx.stream(mx.gpu)``.
    """

    def __init__(
        self,
        weights: Mapping[str, array],
        spec: ModelSpec,
        inventory: ParameterInventory,
        *,
        mx: MlxRuntime,
        precision: Precision = "source-fp32",
    ) -> None:
        if precision not in ("source-fp32", "fast-fp16"):
            raise ValueError(f"Unsupported MuscleMap precision: {precision!r}")
        out_channels = int(spec.out_channels)
        if not 1 <= out_channels <= _TOP_PADDED_CHANNELS:
            raise ValueError(
                f"Expected out_channels in [1, {_TOP_PADDED_CHANNELS}], got {out_channels}"
            )
        self.w = dict(weights)
        self.spec = spec
        self.inventory = inventory
        self.mx = mx
        self.precision: Precision = precision
        self._compute_dtype = mx.float16 if precision == "fast-fp16" else mx.float32
        self._leaky_slope = mx.array(LEAKY_SLOPE, dtype=self._compute_dtype)
        self._filters: dict[str, array] = {}
        self._biases: dict[str, array] = {}
        self._deconv_mm_weights: dict[str, array] = {}
        self._winograd: WinogradConv | None = None
        self._winograd_filters: dict[str, array] = {}
        self._instnorm_kernel: MetalKernel | None = None
        self._instnorm_res_kernel: MetalKernel | None = None
        self._instnorm_statistics_kernel: MetalKernel | None = None
        self._col2im_kernel: MetalKernel | None = None
        # The full-resolution output layer holds most of a call's memory, so the
        # network compiles as two stages and the first is evaluated before the
        # second is built. The operations and their order are those of one graph.
        self._stages = (
            self.mx.compile(self._top_deconv),
            self.mx.compile(self._top_output),
        )
        self._prepared = False

    def _prepare(self) -> None:
        if self._prepared:
            return
        filters: dict[str, array] = {}
        biases: dict[str, array] = {}
        deconv_mm_weights: dict[str, array] = {}
        out_channels = int(self.spec.out_channels)
        if not 1 <= out_channels <= _TOP_PADDED_CHANNELS:
            raise ValueError(
                f"Expected out_channels in [1, {_TOP_PADDED_CHANNELS}], got {out_channels}"
            )
        pad_extra = _TOP_PADDED_CHANNELS - out_channels
        for name, value in self.w.items():
            if name.endswith(".bias"):
                bias = value
                if name in ("model.2.0.conv.bias", "model.2.1.conv.unit0.conv.bias") and pad_extra:
                    bias = self.mx.pad(bias, [(0, pad_extra)])
                biases[name] = self.mx.contiguous(bias.astype(self._compute_dtype))
                continue
            if not name.endswith(".weight") or value.ndim != 4:
                continue
            axes = (1, 2, 3, 0) if name in self.inventory.deconv_weights else (0, 2, 3, 1)
            weight = self.mx.transpose(value, axes)
            if pad_extra:
                if name == "model.2.0.conv.weight":
                    weight = self.mx.pad(weight, [(0, pad_extra), (0, 0), (0, 0), (0, 0)])
                elif name == "model.2.1.conv.unit0.conv.weight":
                    weight = self.mx.pad(
                        weight, [(0, pad_extra), (0, 0), (0, 0), (0, pad_extra)]
                    )
            filters[name] = self.mx.contiguous(weight.astype(self._compute_dtype))
            if self.precision == "fast-fp16" and name in self.inventory.deconv_weights:
                c_out = int(weight.shape[0])
                c_in = int(weight.shape[3])
                packed = self.mx.reshape(
                    self.mx.transpose(weight, (3, 1, 2, 0)), (c_in, 9 * c_out)
                )
                deconv_mm_weights[name] = self.mx.contiguous(packed.astype(self._compute_dtype))
        self._filters = filters
        self._biases = biases
        self._deconv_mm_weights = deconv_mm_weights
        self._winograd = WinogradConv(self.mx)
        self._winograd_filters = {
            name: self._winograd.prepare(weight)
            for name, weight in filters.items()
            if self._is_stride_one_3x3(name)
            and int(weight.shape[0]) % 32 == 0
            and int(weight.shape[3]) % 32 == 0
            and int(weight.shape[0]) + int(weight.shape[3]) >= 256
        }
        self._instnorm_kernel = self.mx.fast.metal_kernel(
            name="nhwc_instnorm_leaky_bias_vec4",
            input_names=["inp", "bias"],
            output_names=["out"],
            source=_INSTNORM_LEAKY_BIAS_SOURCE,
        )
        self._instnorm_res_kernel = self.mx.fast.metal_kernel(
            name="nhwc_instnorm_leaky_bias_res_vec4",
            input_names=["inp", "bias", "res"],
            output_names=["out"],
            source=_INSTNORM_LEAKY_BIAS_RES_SOURCE,
        )
        self._instnorm_statistics_kernel = self.mx.fast.metal_kernel(
            name="nhwc_instnorm_statistics_vec4",
            input_names=["inp", "bias"],
            output_names=["out"],
            source=_INSTNORM_STATISTICS_SOURCE,
        )
        if self.precision == "fast-fp16":
            self._col2im_kernel = self.mx.fast.metal_kernel(
                name="col2im_s2_vec4",
                input_names=["cols"],
                output_names=["out"],
                source=_COL2IM_S2_SOURCE,
            )
        self.mx.eval(
            list(filters.values())
            + list(biases.values())
            + list(deconv_mm_weights.values())
            + list(self._winograd_filters.values())
        )
        self._prepared = True

    def _is_stride_one_3x3(self, name: str) -> bool:
        """Whether ``name`` is the filter of a 3x3 convolution applied with stride one.

        A residual unit that changes resolution has a 3x3 ``residual`` convolution and
        applies it and ``unit0`` with stride two; every other convolution has stride one.
        """
        if name in self.inventory.deconv_weights or self.w[name].shape[2:] != (3, 3):
            return False
        if name.endswith(".residual.weight"):
            return False
        unit, _, subunit = name.partition(".conv.unit")
        if not subunit.startswith("0."):
            return True
        residual = self.w.get(f"{unit}.residual.weight")
        return residual is None or int(residual.shape[2]) == 1

    def _winograd_filter(self, x: array, name: str) -> array | None:
        """Return the prepared filter when MLX would run this convolution through Winograd."""
        prepared = self._winograd_filters.get(f"{name}.weight")
        if prepared is None:
            return None
        batch, height, width, c_in = (int(size) for size in x.shape)
        if not uses_winograd(batch, height, width, c_in, int(prepared.shape[2])):
            return None
        return prepared

    def _require_metal(self) -> None:
        if not self.mx.metal.is_available() or self.mx.default_device().type != self.mx.gpu:
            raise MissingDependencyError(
                "MuscleMap inference requires an available Metal GPU as the MLX default device",
                hint="Run on an Apple Silicon Mac through medmlx_core.import_mlx().",
            )

    def _conv_raw(self, x: array, name: str, *, stride: int = 1, padding: int = 1) -> array:
        prepared = self._winograd_filter(x, name)
        if prepared is not None and self._winograd is not None:
            return self._winograd(x, prepared)
        return self.mx.conv2d(x, self._filters[f"{name}.weight"], stride=stride, padding=padding)

    def _deconv_raw(self, x: array, name: str) -> array:
        weight_name = f"{name}.weight"
        if self._col2im_kernel is not None:
            w_mm = self._deconv_mm_weights[weight_name]
            n = int(x.shape[0])
            h_in = int(x.shape[1])
            w_in = int(x.shape[2])
            c_in = int(x.shape[3])
            c_out = int(w_mm.shape[1]) // 9
            h_out = h_in * 2
            w_out = w_in * 2
            flat = self.mx.reshape(x, (n * h_in * w_in, c_in))
            cols = self.mx.reshape(self.mx.matmul(flat, w_mm), (n, h_in, w_in, 9 * c_out))
            c4 = c_out // 4
            tg_x = min(c4, 32)
            tg_y = 8 if w_out % 8 == 0 else (4 if w_out % 4 == 0 else 2)
            return self._col2im_kernel(
                inputs=[cols],
                template=[("T", cols.dtype)],
                grid=(c4, w_out, n * h_out),
                threadgroup=(tg_x, tg_y, 1),
                output_shapes=[(n, h_out, w_out, c_out)],
                output_dtypes=[cols.dtype],
            )[0]
        return self.mx.conv_transpose2d(
            x,
            self._filters[weight_name],
            stride=2,
            padding=1,
            output_padding=1,
        )

    def _norm(self, x: array) -> array:
        axes = (1, 2)
        x_fp32 = x.astype(self.mx.float32)
        mean = self.mx.mean(x_fp32, axis=axes, keepdims=True)
        variance = self.mx.var(x_fp32, axis=axes, keepdims=True, ddof=0)
        return ((x_fp32 - mean) * self.mx.rsqrt(variance + INSTANCE_NORM_EPS)).astype(x.dtype)

    def _activate(self, x: array) -> array:
        return self.mx.maximum(x, x * self._leaky_slope)

    def _norm_activate(
        self, x: array, bias: array, *, residual: array | None = None
    ) -> array:
        channels = int(x.shape[3])
        if channels >= 64 and channels % 4 == 0:
            c4 = channels // 4
            tg_x = 8 if channels <= 128 else 16
            grid_x = ((c4 + tg_x - 1) // tg_x) * tg_x
            if residual is not None and self._instnorm_res_kernel is not None:
                return self._instnorm_res_kernel(
                    inputs=[x, bias, residual],
                    template=[("T", x.dtype)],
                    grid=(grid_x, 32, int(x.shape[0])),
                    threadgroup=(tg_x, 32, 1),
                    output_shapes=[x.shape],
                    output_dtypes=[x.dtype],
                )[0]
            if residual is None and self._instnorm_kernel is not None:
                return self._instnorm_kernel(
                    inputs=[x, bias],
                    template=[("T", x.dtype)],
                    grid=(grid_x, 32, int(x.shape[0])),
                    threadgroup=(tg_x, 32, 1),
                    output_shapes=[x.shape],
                    output_dtypes=[x.dtype],
                )[0]
        y = self._activate(self._norm(x + bias))
        return y + residual if residual is not None else y

    def _norm_statistics(self, x: array, bias: array) -> array:
        """Return the ``(N, C, 4)`` statistics the fused normalization of ``x`` would use."""
        assert self._instnorm_statistics_kernel is not None
        batch, _, _, channels = (int(size) for size in x.shape)
        c4 = channels // 4
        tg_x = 8 if channels <= 128 else 16
        grid_x = ((c4 + tg_x - 1) // tg_x) * tg_x
        return self._instnorm_statistics_kernel(
            inputs=[x, bias],
            template=[("T", x.dtype)],
            grid=(grid_x, 32, batch),
            threadgroup=(tg_x, 32, 1),
            output_shapes=[(batch, channels, 4)],
            output_dtypes=[self.mx.float32],
        )[0]

    def _convolution(
        self,
        x: array,
        name: str,
        *,
        stride: int,
        transposed: bool = False,
        conv_only: bool = False,
        residual: array | None = None,
    ) -> array:
        raw = (
            self._deconv_raw(x, f"{name}.conv")
            if transposed
            else self._conv_raw(x, f"{name}.conv", stride=stride)
        )
        bias = self._biases[f"{name}.conv.bias"]
        if conv_only:
            y = raw + bias
            return y + residual if residual is not None else y
        return self._norm_activate(raw, bias, residual=residual)

    def _residual_unit(
        self,
        x: array,
        name: str,
        in_channels: int,
        out_channels: int,
        *,
        stride: int,
        subunits: int,
        last_conv_only: bool = False,
    ) -> array:
        if stride == 1 and in_channels == out_channels:
            residual = x
        else:
            kernel = 1 if stride == 1 else 3
            residual = (
                self._conv_raw(
                    x,
                    f"{name}.residual",
                    stride=stride,
                    padding=1 if kernel == 3 else 0,
                )
                + self._biases[f"{name}.residual.bias"]
            )
        y = x
        for unit in range(subunits):
            is_last = unit == subunits - 1
            y = self._convolution(
                y,
                f"{name}.conv.unit{unit}",
                stride=stride if unit == 0 else 1,
                conv_only=last_conv_only and is_last,
                residual=residual if is_last else None,
            )
        return y

    def _up_layer(self, x: array, name: str, out_channels: int) -> array:
        y = self._convolution(x, f"{name}.0", stride=2, transposed=True)
        return self._residual_unit(
            y, f"{name}.1", out_channels, out_channels, stride=1, subunits=1
        )

    def _block(
        self,
        x: array,
        down_name: str,
        up_name: str,
        sub_name: str,
        in_channels: int,
        out_channels: int,
        channels: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> array:
        joined = self._joined(x, down_name, sub_name, in_channels, channels, strides)
        return self._up_layer(joined, up_name, out_channels)

    def _joined(
        self,
        x: array,
        down_name: str,
        sub_name: str,
        in_channels: int,
        channels: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> array:
        """Concatenate one level's down path with the output of the levels below it."""
        channel_values = list(channels)
        stride_values = list(strides)
        here = channel_values[0]
        stride = stride_values[0]
        down = self._residual_unit(
            x,
            down_name,
            in_channels,
            here,
            stride=stride,
            subunits=self.spec.num_res_units,
        )
        if len(channel_values) > 2:
            sub = self._block(
                down,
                f"{sub_name}.submodule.0",
                f"{sub_name}.submodule.2",
                f"{sub_name}.submodule.1",
                here,
                here,
                tuple(channel_values[1:]),
                tuple(stride_values[1:]),
            )
        else:
            sub = self._residual_unit(
                down,
                f"{sub_name}.submodule",
                here,
                channel_values[1],
                stride=1,
                subunits=self.spec.num_res_units,
            )
        return self.mx.concatenate([down, sub], axis=-1)

    def _validate_nhwc_input(self, x: array) -> None:
        self._require_metal()
        if (
            x.ndim != 4
            or int(x.shape[3]) != 1
            or int(x.shape[1]) < 16
            or int(x.shape[2]) < 16
            or int(x.shape[1]) % 16 != 0
            or int(x.shape[2]) % 16 != 0
        ):
            raise ValueError(
                f"Expected NxHxWx1 input with H,W multiples of 16; got {x.shape}"
            )
        if x.dtype not in (self.mx.float32, self._compute_dtype):
            raise ValueError("MuscleMap native UNet requires float32 or model compute dtype input")

    def forward_nhwc_padded(self, x: array) -> array:
        """Return ``(N, H, W, 128)`` logits with channels zero-padded to a 128-wide stride."""
        self._validate_nhwc_input(x)
        self._prepare()
        casted = x if x.dtype == self._compute_dtype else x.astype(self._compute_dtype)
        with self.mx.stream(self.mx.gpu):
            return self._forward_nhwc_padded(casted)

    def forward_nhwc(self, x: array) -> array:
        """Return ``(N, H, W, 114)`` logits for a ``(N, H, W, 1)`` float32/float16 batch."""
        return self.forward_nhwc_padded(x)[..., : self.spec.out_channels]

    def __call__(self, x: array) -> array:
        """Return ``(N, 114, H, W)`` float32 logits for a ``(N, 1, H, W)`` float32 batch.

        Raises:
            MissingDependencyError: Metal is unavailable or no longer the default device.
            ValueError: The input rank, channels, dtype or spatial divisibility is wrong.
        """
        self._require_metal()
        if (
            x.ndim != 4
            or int(x.shape[1]) != 1
            or int(x.shape[2]) < 16
            or int(x.shape[3]) < 16
            or int(x.shape[2]) % 16 != 0
            or int(x.shape[3]) % 16 != 0
        ):
            raise ValueError(
                f"Expected Nx1xHxW float32 input with H,W multiples of 16; got {x.shape}"
            )
        if x.dtype != self.mx.float32:
            raise ValueError("MuscleMap native UNet requires float32 input")
        self._prepare()
        with self.mx.stream(self.mx.gpu):
            channels_last = self.mx.transpose(x, (0, 2, 3, 1)).astype(self._compute_dtype)
            output = self._forward_nhwc_padded(channels_last)[
                ..., : self.spec.out_channels
            ].astype(self.mx.float32)
            return self.mx.contiguous(self.mx.transpose(output, (0, 3, 1, 2)))

    def _forward_nhwc_padded(self, channels_last: array) -> array:
        """Return channel-last logits keeping the 128-channel top alignment.

        The second stage is returned unevaluated, so the caller can fuse its own
        work with it.
        """
        deconv, output = self._stages
        raw = deconv(channels_last)
        self.mx.eval(raw)
        return output(raw)

    def _top_deconv(self, channels_last: array) -> array:
        joined = self._joined(
            channels_last, "model.0", "model.1", 1, self.spec.channels, self.spec.strides
        )
        return self._deconv_raw(joined, "model.2.0.conv")

    def _top_output(self, raw: array) -> array:
        """Normalize the top transposed convolution and apply the final residual unit.

        When the final convolution runs through Winograd, the normalized tensor is
        never stored: its per-channel statistics are computed in one kernel, and the
        convolution's input transform and its residual sum normalize the values they
        read. The values equal those of the stored form.
        """
        bias = self._biases["model.2.0.conv.bias"]
        prepared = self._winograd_filter(raw, "model.2.1.conv.unit0.conv")
        if prepared is None or self._winograd is None:
            return self._residual_unit(
                self._norm_activate(raw, bias),
                "model.2.1",
                _TOP_PADDED_CHANNELS,
                _TOP_PADDED_CHANNELS,
                stride=1,
                subunits=1,
                last_conv_only=True,
            )
        return self._winograd.normalized_residual(
            raw,
            self._norm_statistics(raw, bias),
            prepared,
            self._biases["model.2.1.conv.unit0.conv.bias"],
        )
