"""Native MLX implementation of the MuscleMap v1.4 2D MONAI UNet."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from medmlx_core.errors import MissingDependencyError
from medmlx_core.nax_conv import nax_available
from medmlx_core.typing import MetalKernel, MlxRuntime

from musclemap_mlx.config import (
    INSTANCE_NORM_EPS,
    INSTNORM_LEAKY_HEADER,
    LEAKY_SLOPE,
    ModelSpec,
    ParameterInventory,
)
from musclemap_mlx.winograd import WinogradConv, uses_winograd

if TYPE_CHECKING:
    from mlx.core import array

type Precision = Literal["source-fp32", "fast-fp16"]
_TOP_PADDED_CHANNELS = 128
_TOP_BIAS = "model.2.0.conv.bias"
_CLASSIFIER = "model.2.1.conv.unit0.conv"
# Pixels per batch from which MLX, and ``fast-fp16`` here, run a 3x3 convolution
# through Winograd.
_WINOGRAD_MIN_PIXELS = 4096
# Winograd tiles of blended features classified per convolution call. A 256x256 slice
# has 1,849 and takes one call; a wider slice goes in bands of rows, each holding about
# 0.3 GB of transformed inputs and products.
_CLASSIFY_BAND_TILES = 4096


_REDUCE = """
    for (uint stride = 16; stride > 0; stride >>= 1) {
        if (ty < stride) {
            ADD
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# Mean and reciprocal standard deviation in two passes: the mean about the first
# value, then the squares about that mean. Leaves ``shift`` and ``mean_rel`` in
# scope and the reciprocal standard deviation in ``sh[0][tx]``.
_TWO_PASS_STATISTICS = f"""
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
{_REDUCE.replace("ADD", "sh[ty][tx] += sh[ty + stride][tx];")}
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
{_REDUCE.replace("ADD", "sh[ty][tx] += sh[ty + stride][tx];")}
    if (ty == 0) {{
        sh[0][tx] = rsqrt(sh[0][tx] * inv_hw + {INSTANCE_NORM_EPS}f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

# The same in one pass: the sum and the sum of squares about a shift that is the mean
# of 32 values, one per lane, spread over the rows and columns of the image. The shift
# lies within a fraction of a standard deviation of the mean, so subtracting the
# squared mean costs the variance no accuracy that float16 inputs carry.
_ONE_PASS_STATISTICS = f"""
    threadgroup float4 sh[32][16];
    threadgroup float4 sq[32][16];
    uint sample =
        (((2u * ty + 1u) * HW) / 64u + (((11u * ty + 5u) & 31u) * inp_shape[2]) / 32u) % HW;
    sh[ty][tx] = valid ? (float4(in4[sample * C4 + c4]) + b4) : float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
{_REDUCE.replace("ADD", "sh[ty][tx] += sh[ty + stride][tx];")}
    float4 shift = sh[0][tx] * (1.0f / 32.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 s = float4(0.0f);
    float4 ss = float4(0.0f);
    if (valid) {{
        for (uint hw = ty; hw < HW; hw += 32) {{
            float4 d = (float4(in4[hw * C4 + c4]) + b4) - shift;
            s += d;
            ss += d * d;
        }}
    }}
    sh[ty][tx] = s;
    sq[ty][tx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
{_REDUCE.replace("ADD", "sh[ty][tx] += sh[ty + stride][tx]; sq[ty][tx] += sq[ty + stride][tx];")}
    if (ty == 0) {{
        float inv_hw = 1.0f / (float)HW;
        float4 mean = sh[0][tx] * inv_hw;
        float4 variance = max(sq[0][tx] * inv_hw - mean * mean, float4(0.0f));
        sq[0][tx] = mean;
        sh[0][tx] = rsqrt(variance + {INSTANCE_NORM_EPS}f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 mean_rel = sq[0][tx];
"""


def _instnorm_source(
    *, with_residual: bool = False, statistics_only: bool = False, one_pass: bool = False
) -> str:
    """Bias, instance normalization and LeakyReLU of ``(N, H, W, C)`` in one kernel.

    ``with_residual`` adds a residual after the activation. ``statistics_only`` stops
    before the write pass and stores each channel's bias, shift, mean and reciprocal
    standard deviation as float32 ``(N, C, 4)``; ``normalize`` in ``winograd.py``
    turns a stored value and these four numbers into the value this kernel writes.
    ``one_pass`` reads the input once for the statistics instead of twice.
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
        write = """
    device vec<T, 4>* out4 = (device vec<T, 4>*)(out + (size_t)n * HW * C);
    if (valid) {
        float4 inv_std = sh[0][tx];
        for (uint hw = ty; hw < HW; hw += 32) {
            float4 v = medmlx_instnorm_leaky4(
                float4(in4[hw * C4 + c4]), b4, shift, mean_rel, inv_std
            );
            """ + res_add + """
            out4[hw * C4 + c4] = vec<T, 4>(v);
        }
    }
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
{_ONE_PASS_STATISTICS if one_pass else _TWO_PASS_STATISTICS}
{write}"""



# (N, H, W, C) to the (N * OH * OW, 9 * C) patches of a 3x3, stride-2, padding-1
# convolution, tap-major like a (O, 3, 3, C) filter reshaped to (O, 9 * C).
_IM2COL_S2_SOURCE = """
    uint tap_c4 = thread_position_in_grid.x;
    uint ox = thread_position_in_grid.y;
    uint n_oy = thread_position_in_grid.z;
    uint H = inp_shape[1];
    uint W = inp_shape[2];
    uint C4 = inp_shape[3] >> 2;
    uint OH = (H + 1u) >> 1;
    uint OW = (W + 1u) >> 1;
    uint tap = tap_c4 / C4;
    uint n = n_oy / OH;
    uint oy = n_oy % OH;
    if (tap >= 9u || ox >= OW || n >= inp_shape[0]) return;

    int iy = (int)(2u * oy + tap / 3u) - 1;
    int ix = (int)(2u * ox + tap % 3u) - 1;
    vec<T, 4> value = vec<T, 4>(T(0));
    if (iy >= 0 && ix >= 0 && iy < (int)H && ix < (int)W) {
        const device vec<T, 4>* in4 = (const device vec<T, 4>*)inp;
        value = in4[(((size_t)n * H + (uint)iy) * W + (uint)ix) * C4 + tap_c4 % C4];
    }
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;
    out4[(((size_t)n * OH + oy) * OW + ox) * 9u * C4 + tap_c4] = value;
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


@dataclass(frozen=True, slots=True)
class _NetworkMetalKernels:
    instnorm: MetalKernel
    instnorm_res: MetalKernel
    instnorm_statistics: MetalKernel
    col2im: MetalKernel | None = None
    im2col: MetalKernel | None = None


@lru_cache(maxsize=8)
def _network_kernels(mx: MlxRuntime, *, one_pass: bool) -> _NetworkMetalKernels:
    prefix = "nhwc_instnorm_one_pass" if one_pass else "nhwc_instnorm"
    col2im = (
        mx.fast.metal_kernel(
            name="col2im_s2_vec4",
            input_names=["cols"],
            output_names=["out"],
            source=_COL2IM_S2_SOURCE,
        )
        if one_pass
        else None
    )
    im2col = (
        mx.fast.metal_kernel(
            name="im2col_s2_vec4",
            input_names=["inp"],
            output_names=["out"],
            source=_IM2COL_S2_SOURCE,
        )
        if one_pass
        else None
    )
    return _NetworkMetalKernels(
        instnorm=mx.fast.metal_kernel(
            name=f"{prefix}_leaky_bias_vec4",
            input_names=["inp", "bias"],
            output_names=["out"],
            source=_instnorm_source(one_pass=one_pass),
            header=INSTNORM_LEAKY_HEADER,
        ),
        instnorm_res=mx.fast.metal_kernel(
            name=f"{prefix}_leaky_bias_res_vec4",
            input_names=["inp", "bias", "res"],
            output_names=["out"],
            source=_instnorm_source(with_residual=True, one_pass=one_pass),
            header=INSTNORM_LEAKY_HEADER,
        ),
        instnorm_statistics=mx.fast.metal_kernel(
            name=f"{prefix}_statistics_vec4",
            input_names=["inp", "bias"],
            output_names=["out"],
            source=_instnorm_source(statistics_only=True, one_pass=one_pass),
            header=INSTNORM_LEAKY_HEADER,
        ),
        col2im=col2im,
        im2col=im2col,
    )


def _weakly_bound(method: Callable[[array], array]) -> Callable[[array], array]:
    """Return a function that calls ``method`` without owning its instance.

    A compiled stage stored on the network would otherwise form a reference cycle
    with it, and the weights would stay allocated after the last use until Python's
    cycle collector ran.
    """
    weak = weakref.WeakMethod(method)

    def call(x: array) -> array:
        bound = weak()
        if bound is None:
            raise RuntimeError("MuscleMap network instance has been collected")
        return bound(x)

    return call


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
        self._winograd_min_channels = 128 if precision == "fast-fp16" else 256
        self._leaky_slope = mx.array(LEAKY_SLOPE, dtype=self._compute_dtype)
        self._filters: dict[str, array] = {}
        self._biases: dict[str, array] = {}
        self._deconv_mm_weights: dict[str, array] = {}
        self._strided_mm_weights: dict[str, tuple[array, array]] = {}
        self._pointwise_mm_weights: dict[str, array] = {}
        self._winograd: WinogradConv | None = None
        self._winograd_filters: dict[str, array] = {}
        self._classifier: tuple[array, array] | None = None
        self._kernels: _NetworkMetalKernels | None = None
        # The full-resolution output layer holds most of a call's memory, so the
        # network compiles as two stages and the first is evaluated before the
        # second is built. The operations and their order are those of one graph.
        self._stages = (
            self.mx.compile(_weakly_bound(self._top_deconv)),
            self.mx.compile(_weakly_bound(self._top_output)),
        )
        self._prepared = False

    def _prepare(self) -> None:
        if self._prepared:
            return
        self._require_metal()
        filters: dict[str, array] = {}
        biases: dict[str, array] = {}
        deconv_mm_weights: dict[str, array] = {}
        pad_extra = _TOP_PADDED_CHANNELS - int(self.spec.out_channels)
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
        strided_mm_weights: dict[str, tuple[array, array]] = {}
        pointwise_mm_weights: dict[str, array] = {}
        if self.precision == "fast-fp16" and nax_available(self.mx):
            # On the M5 neural accelerators ``mx.matmul`` multiplies float16 about
            # 2.5 times faster than ``mx.conv2d``. A residual convolution is therefore
            # a matrix product: 1x1 directly, and 3x3 with stride 2 on patches that
            # are gathered once and shared with the unit's ``unit0`` convolution.
            for name, weight in filters.items():
                unit, _, suffix = name.partition(".residual.")
                c_out, kernel_h, kernel_w, c_in = (int(size) for size in weight.shape)
                if suffix != "weight":
                    continue
                packed = self.mx.contiguous(self.mx.reshape(weight, (c_out, -1)).T)
                if (kernel_h, kernel_w) == (1, 1):
                    pointwise_mm_weights[name] = packed
                elif c_in % 4 == 0:
                    first = filters[f"{unit}.conv.unit0.conv.weight"]
                    strided_mm_weights[unit] = (
                        self.mx.contiguous(self.mx.reshape(first, (c_out, -1)).T),
                        packed,
                    )
        self._filters = filters
        self._biases = biases
        self._deconv_mm_weights = deconv_mm_weights
        self._strided_mm_weights = strided_mm_weights
        self._pointwise_mm_weights = pointwise_mm_weights
        self._winograd = WinogradConv(self.mx)
        self._winograd_filters = {
            name: self._winograd.prepare(weight)
            for name, weight in filters.items()
            if self._is_stride_one_3x3(name)
            and int(weight.shape[0]) % 32 == 0
            and int(weight.shape[3]) % 32 == 0
            and int(weight.shape[0]) + int(weight.shape[3]) >= self._winograd_min_channels
        }
        if self.blends_features:
            # The once-per-slice classifier of :meth:`classify` stays in float32.
            classifier_weight = self.mx.transpose(self.w[f"{_CLASSIFIER}.weight"], (0, 2, 3, 1))
            classifier_bias = self.w[f"{_CLASSIFIER}.bias"]
            if pad_extra:
                classifier_weight = self.mx.pad(
                    classifier_weight, [(0, pad_extra), (0, 0), (0, 0), (0, pad_extra)]
                )
                classifier_bias = self.mx.pad(classifier_bias, [(0, pad_extra)])
            self._classifier = (
                self._winograd.prepare(
                    self.mx.contiguous(classifier_weight.astype(self.mx.float32))
                ),
                self.mx.contiguous(classifier_bias.astype(self.mx.float32)),
            )
        # ``fast-fp16`` reads each tensor once for its statistics; ``source-fp32`` keeps
        # the two-pass centered variance.
        self._kernels = _network_kernels(self.mx, one_pass=self.precision == "fast-fp16")
        self.mx.eval(
            list(filters.values())
            + list(biases.values())
            + list(deconv_mm_weights.values())
            + [weight for pair in strided_mm_weights.values() for weight in pair]
            + list(pointwise_mm_weights.values())
            + list(self._winograd_filters.values())
            + list(self._classifier or ())
        )
        self._prepared = True

    @property
    def blends_features(self) -> bool:
        """Whether sliding-window callers blend top features and classify once per slice.

        The final residual unit is linear: ``(conv(y) + bias) + y`` of the normalized
        top tensor ``y``. ``fast-fp16`` uses that to run it on the Gaussian blend of the
        windows' ``y`` (:meth:`forward_top_features`, then :meth:`classify`) instead of
        once per window. The two orders weight a 3x3 neighborhood by the importance at
        its center or at each tap, so they differ slightly; ``source-fp32`` keeps the
        publisher's per-window order.
        """
        return self.precision == "fast-fp16"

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
        """Return the prepared filter when this convolution runs through Winograd.

        ``source-fp32`` follows MLX's own choice, so its values are those of
        ``mx.conv2d``. ``fast-fp16`` also takes the 64-channel convolutions MLX
        computes directly, which need a fifth of the multiplications this way.
        """
        prepared = self._winograd_filters.get(f"{name}.weight")
        if prepared is None:
            return None
        batch, height, width, c_in = (int(size) for size in x.shape)
        c_out = int(prepared.shape[2])
        if self.precision == "fast-fp16":
            return prepared if batch * height * width >= _WINOGRAD_MIN_PIXELS else None
        if not uses_winograd(batch, height, width, c_in, c_out):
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
        pointwise = self._pointwise_mm_weights.get(f"{name}.weight")
        if pointwise is not None:
            flat = self.mx.reshape(x, (-1, int(x.shape[3])))
            return self.mx.reshape(self.mx.matmul(flat, pointwise), (*x.shape[:3], -1))
        return self.mx.conv2d(x, self._filters[f"{name}.weight"], stride=stride, padding=padding)

    def _strided_pair(self, x: array, name: str) -> tuple[array, array]:
        """Return the stride-2 ``unit0`` and ``residual`` convolutions of unit ``name``."""
        kernels = self._kernels
        if kernels is None or kernels.im2col is None:
            raise RuntimeError("MuscleMap stride-2 im2col Metal kernel is not prepared")
        batch, height, width, channels = (int(size) for size in x.shape)
        h_out, w_out = (height + 1) // 2, (width + 1) // 2
        c4 = channels // 4
        patches = kernels.im2col(
            inputs=[x],
            template=[("T", x.dtype)],
            grid=(9 * c4, w_out, batch * h_out),
            threadgroup=(min(c4, 32), 8 if w_out % 8 == 0 else 1, 1),
            output_shapes=[(batch * h_out * w_out, 9 * channels)],
            output_dtypes=[x.dtype],
        )[0]
        unit0, residual = self._strided_mm_weights[name]
        shape = (batch, h_out, w_out, int(unit0.shape[1]))
        return (
            self.mx.reshape(self.mx.matmul(patches, unit0), shape),
            self.mx.reshape(self.mx.matmul(patches, residual), shape),
        )

    def _deconv_raw(self, x: array, name: str) -> array:
        weight_name = f"{name}.weight"
        kernels = self._kernels
        if kernels is not None and kernels.col2im is not None:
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
            return kernels.col2im(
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
        kernels = self._kernels
        if channels >= 64 and channels % 4 == 0 and kernels is not None:
            c4 = channels // 4
            tg_x = 8 if channels <= 128 else 16
            grid_x = ((c4 + tg_x - 1) // tg_x) * tg_x
            if residual is not None:
                return kernels.instnorm_res(
                    inputs=[x, bias, residual],
                    template=[("T", x.dtype)],
                    grid=(grid_x, 32, int(x.shape[0])),
                    threadgroup=(tg_x, 32, 1),
                    output_shapes=[x.shape],
                    output_dtypes=[x.dtype],
                )[0]
            return kernels.instnorm(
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
        kernels = self._kernels
        if kernels is None:
            raise RuntimeError("MuscleMap InstanceNorm statistics kernel is not prepared")
        batch, _, _, channels = (int(size) for size in x.shape)
        c4 = channels // 4
        tg_x = 8 if channels <= 128 else 16
        grid_x = ((c4 + tg_x - 1) // tg_x) * tg_x
        return kernels.instnorm_statistics(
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
        raw: array | None = None,
    ) -> array:
        """Apply convolution ``name`` with its bias, normalization and activation.

        ``raw`` is the convolution's output when the caller has already computed it.
        """
        if raw is None:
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
        first_raw: array | None = None
        if stride == 1 and in_channels == out_channels:
            residual = x
        elif name in self._strided_mm_weights:
            first_raw, residual = self._strided_pair(x, name)
            residual = residual + self._biases[f"{name}.residual.bias"]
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
                raw=first_raw if unit == 0 else None,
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

    def forward_top_features(self, x: array) -> tuple[array, array]:
        """Return the top transposed convolution and its normalization statistics.

        The first array is ``(N, H, W, 128)`` in the compute dtype, before bias and
        instance normalization, and is evaluated. The second is the lazy float32
        ``(N, 128, 4)`` bias, shift, mean and reciprocal standard deviation of each
        channel, from which a reader computes the normalized, activated value the
        final residual unit takes as input.
        """
        self._validate_nhwc_input(x)
        self._prepare()
        casted = x if x.dtype == self._compute_dtype else x.astype(self._compute_dtype)
        with self.mx.stream(self.mx.gpu):
            raw = self._stages[0](casted)
            self.mx.eval(raw)
            return raw, self._norm_statistics(raw, self._biases[_TOP_BIAS])

    def classify(self, blend: array, weights: array) -> array:
        """Return float32 ``(H, W, 128)`` logits of one slice of blended top features.

        ``blend`` is the float32 ``(H, W, 128)`` Gaussian-weighted sum of the windows'
        normalized top features and ``weights`` the positive ``(H, W)`` sum of those
        window weights. Applies the final residual unit, ``(conv(y) + bias) + y``, to
        ``y = blend / weights`` in float32. Rows are convolved in bands with a one-row
        halo, so each band sees the neighbors the whole slice would give it, and each
        band is evaluated before the next is built, so one band's products are held at
        a time.
        """
        self._prepare()
        if self._winograd is None or self._classifier is None:
            raise RuntimeError("MuscleMap classifier requires fast-fp16 preparation")
        prepared, bias = self._classifier
        height, width = int(blend.shape[0]), int(blend.shape[1])
        band_rows = 6 * max(1, _CLASSIFY_BAND_TILES // -(-width // 6))
        with self.mx.stream(self.mx.gpu):
            bands: list[array] = []
            for start in range(0, height, band_rows):
                end = min(start + band_rows, height)
                top = max(start - 1, 0)
                rows = slice(top, min(end + 1, height))
                band = self._winograd.blended_residual(
                    blend[rows][None], weights[rows][None], prepared, bias
                )
                bands.append(band[0, start - top : end - top])
                self.mx.eval(bands[-1])
            return bands[0] if len(bands) == 1 else self.mx.concatenate(bands, axis=0)

    def __call__(self, x: array) -> array:
        """Return ``(N, 114, H, W)`` float32 logits for a ``(N, 1, H, W)`` float32 batch.

        Raises:
            MissingDependencyError: Metal is unavailable or no longer the default device.
            ValueError: The input rank, channels, dtype or spatial divisibility is wrong.
        """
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
        bias = self._biases[_TOP_BIAS]
        prepared = self._winograd_filter(raw, _CLASSIFIER)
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
            self._biases[f"{_CLASSIFIER}.bias"],
        )
