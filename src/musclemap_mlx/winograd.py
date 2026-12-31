"""Winograd F(6, 3) convolution with prepared filters, equal to ``mx.conv2d`` bit for bit.

MLX 0.32.5 runs large 3x3, stride-1 convolutions through Winograd F(6, 3): it
transforms the filters, copies the input into a zero-padded buffer, transforms
8x8 input tiles, multiplies the 64 tile positions as one batched matrix product
and transforms the products back to 6x6 output tiles. The filter transform and
the padded copy are repeated on every call although the filters never change.

This module keeps that arithmetic (the same transform matrices, the same order
of the SIMD-group matrix products and the same batched ``mx.matmul``) and removes
the repeated work: filters are transformed once by :meth:`WinogradConv.prepare`
and padding is applied while tiles are read. :func:`uses_winograd` states the
condition under which MLX itself picks Winograd, so a caller that follows it
gets the values ``mx.conv2d`` returns.

:meth:`WinogradConv.normalized_residual` also folds a preceding instance
normalization and the following bias and residual sum into the transforms, so
the normalized tensor is used twice but never stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from medmlx_core.typing import MetalKernel, MlxRuntime
from medmlx_core.winograd import (
    WINOGRAD_INPUT_SOURCE,
    WINOGRAD_OUTPUT_SOURCE,
    WINOGRAD_TABLES,
    WinogradConv2D,
    winograd_conv2d,
)
from medmlx_core.winograd import uses_winograd as uses_winograd

from musclemap_mlx.config import INSTNORM_LEAKY_HEADER

if TYPE_CHECKING:
    from mlx.core import array

# How a fused kernel reads its image: instance-normalized from per-channel statistics,
# or as a sliding-window blend divided by the summed window weights.
type _Read = Literal["normalized", "blended"]

# Instance normalization and LeakyReLU of one stored value from its channel statistics
# (bias, shift, mean, 1 / std): the arithmetic of the fused normalization kernel in
# ``network.py``, rounded to T like the tensor that kernel writes.
_HEADER = (
    WINOGRAD_TABLES
    + INSTNORM_LEAKY_HEADER
    + """
template <typename T>
inline T normalize(T x, float4 stat) {
    return T(medmlx_instnorm_leaky(float(x), stat.x, stat.y, stat.z, stat.w));
}
"""
)

# The statistics of the channel a lane works on; ``tile.z`` is the image.
_STATISTICS = """const float4 stat = ((const device float4*)statistics)[
            (size_t)tile.z * statistics_shape[1] + base + lane];"""

# The summed window weights of pixel (y, x) of image ``tile.z``.
_WEIGHT = "weights[((size_t)tile.z * H + y) * W + x]"


def _fuse(source: str, loop: str, expression: str, replacement: str, read: _Read) -> str:
    """Specialize core's tile transforms only at their channel loop and image access."""
    if source.count(loop) != 1 or source.count(expression) != 1:
        raise RuntimeError("Incompatible medmlx-core Winograd transform source")
    if read == "normalized":
        source = source.replace(loop, loop + "\n        " + _STATISTICS)
    return source.replace(expression, replacement)


def _input_source(read: _Read) -> str:
    """(N, H, W, C) to (64, tiles, C), reading zero outside the image.

    A threadgroup of four SIMD groups owns one 8x8 input tile and each group loads a
    4x4 quadrant. ``normalized`` reads the tensor before instance normalization and
    normalizes each value on the way in; ``blended`` divides each value by the summed
    window weights of its pixel.
    """
    stored = "image[((size_t)y * W + x) * C + base + lane]"
    load = {
        "normalized": f"normalize({stored}, stat)",
        "blended": f"{stored} / {_WEIGHT}",
    }[read]
    return _fuse(
        WINOGRAD_INPUT_SOURCE, "for (int base = 0; base < C; base += 32) {", stored, load, read
    )


def _output_source(residual: _Read) -> str:
    """(64, tiles, O) products to (N, H, W, O); each SIMD group writes a 3x3 quadrant.

    A ``residual`` adds a bias and then the convolution's own input, read from the
    ``residual`` tensor the way the input transform read it.
    """
    value = "shared[kh + h][kw + w][lane]"
    added = {
        "normalized": "normalize(residual[offset], stat)",
        "blended": f"residual[offset] / {_WEIGHT}",
    }[residual]
    # Two sums, each rounded to T, like the elementwise (conv + bias) + residual.
    value = f"static_cast<T>(static_cast<T>({value} + bias[base + lane]) + {added})"
    return _fuse(
        WINOGRAD_OUTPUT_SOURCE, "for (int base = 0; base < O; base += 32) {",
        "out[offset] = shared[kh + h][kw + w][lane];", f"out[offset] = {value};", residual,
    )


@dataclass(frozen=True, slots=True)
class _FusedWinogradKernels:
    normalized_input: MetalKernel
    normalized_output: MetalKernel
    blended_input: MetalKernel
    blended_output: MetalKernel


@lru_cache(maxsize=4)
def _fused_kernels(mx: MlxRuntime) -> _FusedWinogradKernels:
    return _FusedWinogradKernels(
        normalized_input=mx.fast.metal_kernel(
            name="winograd_input_transform_normalized",
            input_names=["inp", "statistics"],
            output_names=["out"],
            source=_input_source("normalized"),
            header=_HEADER,
        ),
        normalized_output=mx.fast.metal_kernel(
            name="winograd_output_transform_bias_normalized_residual",
            input_names=["products", "image_shape", "bias", "residual", "statistics"],
            output_names=["out"],
            source=_output_source("normalized"),
            header=_HEADER,
        ),
        blended_input=mx.fast.metal_kernel(
            name="winograd_input_transform_blended",
            input_names=["inp", "weights"],
            output_names=["out"],
            source=_input_source("blended"),
            header=_HEADER,
        ),
        blended_output=mx.fast.metal_kernel(
            name="winograd_output_transform_bias_blended_residual",
            input_names=["products", "image_shape", "bias", "residual", "weights"],
            output_names=["out"],
            source=_output_source("blended"),
            header=_HEADER,
        ),
    )


@lru_cache(maxsize=64)
def _image_shape_mx(mx: MlxRuntime, height: int, width: int) -> array:
    return mx.array([height, width], dtype=mx.int32)


class WinogradConv(WinogradConv2D):
    """3x3, stride-1, zero-padded convolution and fused MuscleMap residual stages."""

    def __init__(self, mx: MlxRuntime) -> None:
        self._mx = mx
        self._base = winograd_conv2d(mx)
        self._fused = _fused_kernels(mx)

    def prepare(self, filters: array) -> array:
        """Transform ``(O, 3, 3, C)`` filters via the shared core Winograd kernel."""
        return self._base.prepare(filters)

    def __call__(self, x: array, prepared: array) -> array:
        """Convolve ``(N, H, W, C)`` with prepared filters via the shared core kernel."""
        return self._base(x, prepared)

    def normalized_residual(
        self, raw: array, statistics: array, prepared: array, bias: array
    ) -> array:
        """Return ``(conv(y) + bias) + y`` for the instance-normalized ``y`` of ``raw``.

        ``statistics`` is the float32 ``(N, C, 4)`` array of per-channel bias, shift, mean
        and reciprocal standard deviation. ``y`` is computed where it is read and never
        stored. The two sums round like the elementwise ``(conv + bias) + y`` on a stored
        ``y``. Input and output channel counts must match.
        """
        batch, height, width, channels = (int(size) for size in raw.shape)
        tiles_h = -(-height // 6)
        tiles_w = -(-width // 6)
        grid = (32 * tiles_w, 2 * tiles_h, 2 * batch)
        threadgroup = (32, 2, 2)
        encoded = self._fused.normalized_input(
            inputs=[raw, statistics],
            template=[("T", raw.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(64, batch * tiles_h * tiles_w, channels)],
            output_dtypes=[raw.dtype],
        )[0]
        products = self._mx.matmul(encoded, prepared)
        image_shape = _image_shape_mx(self._mx, height, width)
        return self._fused.normalized_output(
            inputs=[products, image_shape, bias, raw, statistics],
            template=[("T", raw.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(batch, height, width, channels)],
            output_dtypes=[raw.dtype],
        )[0]

    def blended_residual(
        self, blend: array, weights: array, prepared: array, bias: array
    ) -> array:
        """Return ``(conv(y) + bias) + y`` for ``y = blend / weights``.

        ``blend`` is ``(N, H, W, C)`` and ``weights`` the positive ``(N, H, W)`` float32
        divisor of each pixel: a sliding-window sum and the summed window weights. ``y``
        is computed where it is read and never stored. Input and output channel counts
        must match.
        """
        batch, height, width, channels = (int(size) for size in blend.shape)
        tiles_h = -(-height // 6)
        tiles_w = -(-width // 6)
        grid = (32 * tiles_w, 2 * tiles_h, 2 * batch)
        threadgroup = (32, 2, 2)
        encoded = self._fused.blended_input(
            inputs=[blend, weights],
            template=[("T", blend.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(64, batch * tiles_h * tiles_w, channels)],
            output_dtypes=[blend.dtype],
        )[0]
        products = self._mx.matmul(encoded, prepared)
        image_shape = _image_shape_mx(self._mx, height, width)
        return self._fused.blended_output(
            inputs=[products, image_shape, bias, blend, weights],
            template=[("T", blend.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(batch, height, width, channels)],
            output_dtypes=[blend.dtype],
        )[0]
