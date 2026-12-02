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

if TYPE_CHECKING:
    from mlx.core import array

type Precision = Literal["source-fp32", "fast-fp16"]
_TOP_PADDED_CHANNELS = 128
_INSTNORM_LEAKY_BIAS_SOURCE = f"""
    uint c4 = thread_position_in_grid.x;
    uint n = thread_position_in_grid.z;
    uint tx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint C = inp_shape[3];
    uint C4 = C >> 2;
    if (c4 >= C4) return;
    uint HW = inp_shape[1] * inp_shape[2];

    const device vec<T, 4>* in4 = (const device vec<T, 4>*)(inp + (size_t)n * HW * C);
    const device vec<T, 4>* b4_ptr = (const device vec<T, 4>*)bias;
    device vec<T, 4>* out4 = (device vec<T, 4>*)(out + (size_t)n * HW * C);

    float4 b4 = float4(b4_ptr[c4]);
    float4 s = float4(0.0f);
    float4 ss = float4(0.0f);
    for (uint hw = ty; hw < HW; hw += 32) {{
        float4 v = float4(in4[hw * C4 + c4]) + b4;
        s += v;
        ss += v * v;
    }}

    threadgroup float4 sh_s[32][16];
    threadgroup float4 sh_ss[32][16];
    sh_s[ty][tx] = s;
    sh_ss[ty][tx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16; stride > 0; stride >>= 1) {{
        if (ty < stride) {{
            sh_s[ty][tx] += sh_s[ty + stride][tx];
            sh_ss[ty][tx] += sh_ss[ty + stride][tx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (ty == 0) {{
        float inv_hw = 1.0f / (float)HW;
        float4 mean = sh_s[0][tx] * inv_hw;
        float4 var = max(sh_ss[0][tx] * inv_hw - mean * mean, float4(0.0f));
        sh_s[0][tx] = mean;
        sh_ss[0][tx] = rsqrt(var + {INSTANCE_NORM_EPS}f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 mean = sh_s[0][tx];
    float4 inv_std = sh_ss[0][tx];
    for (uint hw = ty; hw < HW; hw += 32) {{
        float4 v = float4(in4[hw * C4 + c4]) + b4;
        v = (v - mean) * inv_std;
        v = select(v * {LEAKY_SLOPE}f, v, v >= 0.0f);
        out4[hw * C4 + c4] = vec<T, 4>(v);
    }}
"""

_INSTNORM_LEAKY_BIAS_RES_SOURCE = f"""
    uint c4 = thread_position_in_grid.x;
    uint n = thread_position_in_grid.z;
    uint tx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint C = inp_shape[3];
    uint C4 = C >> 2;
    if (c4 >= C4) return;
    uint HW = inp_shape[1] * inp_shape[2];

    const device vec<T, 4>* in4 = (const device vec<T, 4>*)(inp + (size_t)n * HW * C);
    const device vec<T, 4>* b4_ptr = (const device vec<T, 4>*)bias;
    const device vec<T, 4>* res4 = (const device vec<T, 4>*)(res + (size_t)n * HW * C);
    device vec<T, 4>* out4 = (device vec<T, 4>*)(out + (size_t)n * HW * C);

    float4 b4 = float4(b4_ptr[c4]);
    float4 s = float4(0.0f);
    float4 ss = float4(0.0f);
    for (uint hw = ty; hw < HW; hw += 32) {{
        float4 v = float4(in4[hw * C4 + c4]) + b4;
        s += v;
        ss += v * v;
    }}

    threadgroup float4 sh_s[32][16];
    threadgroup float4 sh_ss[32][16];
    sh_s[ty][tx] = s;
    sh_ss[ty][tx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16; stride > 0; stride >>= 1) {{
        if (ty < stride) {{
            sh_s[ty][tx] += sh_s[ty + stride][tx];
            sh_ss[ty][tx] += sh_ss[ty + stride][tx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (ty == 0) {{
        float inv_hw = 1.0f / (float)HW;
        float4 mean = sh_s[0][tx] * inv_hw;
        float4 var = max(sh_ss[0][tx] * inv_hw - mean * mean, float4(0.0f));
        sh_s[0][tx] = mean;
        sh_ss[0][tx] = rsqrt(var + {INSTANCE_NORM_EPS}f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 mean = sh_s[0][tx];
    float4 inv_std = sh_ss[0][tx];
    for (uint hw = ty; hw < HW; hw += 32) {{
        float4 v = float4(in4[hw * C4 + c4]) + b4;
        v = (v - mean) * inv_std;
        v = select(v * {LEAKY_SLOPE}f, v, v >= 0.0f);
        v += float4(res4[hw * C4 + c4]);
        out4[hw * C4 + c4] = vec<T, 4>(v);
    }}
"""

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
        self._instnorm_kernel: MetalKernel | None = None
        self._instnorm_res_kernel: MetalKernel | None = None
        self._col2im_kernel: MetalKernel | None = None
        self._compiled_forward_nhwc_padded = self.mx.compile(self._forward_nhwc_padded)
        self._prepared = False

    def _prepare(self) -> None:
        if self._prepared:
            return
        filters: dict[str, array] = {}
        biases: dict[str, array] = {}
        deconv_mm_weights: dict[str, array] = {}
        pad_extra = _TOP_PADDED_CHANNELS - self.spec.out_channels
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
        if self.precision == "fast-fp16":
            self._col2im_kernel = self.mx.fast.metal_kernel(
                name="col2im_s2_vec4",
                input_names=["cols"],
                output_names=["out"],
                source=_COL2IM_S2_SOURCE,
            )
        self.mx.eval(
            list(filters.values()) + list(biases.values()) + list(deconv_mm_weights.values())
        )
        self._prepared = True

    def _require_metal(self) -> None:
        if not self.mx.metal.is_available() or self.mx.default_device().type != self.mx.gpu:
            raise MissingDependencyError(
                "MuscleMap inference requires an available Metal GPU as the MLX default device",
                hint="Run on an Apple Silicon Mac through medmlx_core.import_mlx().",
            )

    def _conv_raw(self, x: array, name: str, *, stride: int = 1, padding: int = 1) -> array:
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
            cols = self.mx.contiguous(
                self.mx.reshape(self.mx.matmul(flat, w_mm), (n, h_in, w_in, 9 * c_out))
            )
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
            contiguous = self.mx.contiguous(x)
            tg_x = 8 if channels <= 128 else 16
            if residual is not None and self._instnorm_res_kernel is not None:
                res_contig = self.mx.contiguous(residual)
                return self._instnorm_res_kernel(
                    inputs=[contiguous, bias, res_contig],
                    template=[("T", contiguous.dtype)],
                    grid=(channels // 4, 32, int(contiguous.shape[0])),
                    threadgroup=(tg_x, 32, 1),
                    output_shapes=[contiguous.shape],
                    output_dtypes=[contiguous.dtype],
                )[0]
            if residual is None and self._instnorm_kernel is not None:
                return self._instnorm_kernel(
                    inputs=[contiguous, bias],
                    template=[("T", contiguous.dtype)],
                    grid=(channels // 4, 32, int(contiguous.shape[0])),
                    threadgroup=(tg_x, 32, 1),
                    output_shapes=[contiguous.shape],
                    output_dtypes=[contiguous.dtype],
                )[0]
        y = self._activate(self._norm(x + bias))
        return y + residual if residual is not None else y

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

    def _up_layer(
        self, x: array, name: str, in_channels: int, out_channels: int, *, is_top: bool
    ) -> array:
        y = self._convolution(x, f"{name}.0", stride=2, transposed=True)
        return self._residual_unit(
            y,
            f"{name}.1",
            out_channels,
            out_channels,
            stride=1,
            subunits=1,
            last_conv_only=is_top,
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
        *,
        is_top: bool,
    ) -> array:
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
                is_top=False,
            )
            up_channels = here * 2
        else:
            next_channels = channel_values[1]
            sub = self._residual_unit(
                down,
                f"{sub_name}.submodule",
                here,
                next_channels,
                stride=1,
                subunits=self.spec.num_res_units,
            )
            up_channels = here + next_channels
        joined = self.mx.concatenate([down, sub], axis=-1)
        return self._up_layer(joined, up_name, up_channels, out_channels, is_top=is_top)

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
            return self._compiled_forward_nhwc_padded(casted)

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
            output = self._compiled_forward_nhwc_padded(channels_last)[
                ..., : self.spec.out_channels
            ].astype(self.mx.float32)
            return self.mx.contiguous(self.mx.transpose(output, (0, 3, 1, 2)))

    def _forward_nhwc_padded(self, channels_last: array) -> array:
        """Build the channel-last graph keeping the 128-channel top alignment."""
        return self._block(
            channels_last,
            "model.0",
            "model.2",
            "model.1",
            1,
            _TOP_PADDED_CHANNELS,
            self.spec.channels,
            self.spec.strides,
            is_top=True,
        )
