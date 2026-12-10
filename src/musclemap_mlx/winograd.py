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

from typing import TYPE_CHECKING, Literal

from medmlx_core.typing import MlxRuntime

from musclemap_mlx.config import LEAKY_SLOPE

if TYPE_CHECKING:
    from mlx.core import array

# How a kernel reads its image: as stored, instance-normalized from per-channel
# statistics, or as a sliding-window blend divided by the summed window weights.
type _Read = Literal["stored", "normalized", "blended"]

# Rows are the interpolation points 0, +-1, +-2, +-1/2 and infinity.
_TABLES = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

constant float WINOGRAD_INPUT[8][8] = {
    {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f},
    {0.00f, 1.00f, -1.00f, 0.50f, -0.50f, 2.00f, -2.00f, -1.00f},
    {-5.25f, 1.00f, 1.00f, 0.25f, 0.25f, 4.00f, 4.00f, 0.00f},
    {0.00f, -4.25f, 4.25f, -2.50f, 2.50f, -2.50f, 2.50f, 5.25f},
    {5.25f, -4.25f, -4.25f, -1.25f, -1.25f, -5.00f, -5.00f, 0.00f},
    {0.00f, 1.00f, -1.00f, 2.00f, -2.00f, 0.50f, -0.50f, -5.25f},
    {-1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 0.00f},
    {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 1.00f},
};
constant float WINOGRAD_OUTPUT[8][8] = {
    {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f},
    {1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 0.00f, 0.00f},
    {1.00f, -1.00f, 1.00f, -1.00f, 1.00f, -1.00f, 0.00f, 0.00f},
    {1.00f, 2.00f, 4.00f, 8.00f, 16.00f, 32.00f, 0.00f, 0.00f},
    {1.00f, -2.00f, 4.00f, -8.00f, 16.00f, -32.00f, 0.00f, 0.00f},
    {1.00f, 0.50f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.00f, 0.00f},
    {1.00f, -0.50f, 0.25f, -0.125f, 0.0625f, -0.03125f, 0.00f, 0.00f},
    {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 1.00f, 0.00f, 0.00f},
};
constant float WINOGRAD_FILTER[8][8] = {
    {1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {-2.0 / 9.00, -2.0 / 9.00, -2.0 / 9.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {-2.0 / 9.00, 2.0 / 9.00, -2.0 / 9.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {1.0 / 90.0, 1.0 / 45.0, 2.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {1.0 / 90.0, -1.0 / 45.0, 2.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {32.0 / 45.0, 16.0 / 45.0, 8.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {32.0 / 45.0, -16.0 / 45.0, 8.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00},
};

"""

# Instance normalization and LeakyReLU of one stored value from its channel statistics
# (bias, shift, mean, 1 / std): the arithmetic of the fused normalization kernel in
# ``network.py``, rounded to T like the tensor that kernel writes.
_HEADER = _TABLES + f"""
template <typename T>
inline T normalize(T x, float4 stat) {{
    float v = ((float(x) + stat.x) - stat.y) - stat.z;
    v *= stat.w;
    v = v >= 0.0f ? v : v * {LEAKY_SLOPE}f;
    return T(v);
}}
"""

# The statistics of the channel a lane works on; ``tile.z`` is the image.
_STATISTICS = """const float4 stat = ((const device float4*)statistics)[
            (size_t)tile.z * statistics_shape[1] + base + lane];"""

# The summed window weights of pixel (y, x) of image ``tile.z``.
_WEIGHT = "weights[((size_t)tile.z * H + y) * W + x]"

# A SIMD group of 32 lanes holds one 8x8 simdgroup_matrix; each lane owns the two
# neighbouring elements (sm, sn) and (sm, sn + 1).
_LANE = """
    const ushort lane = thread_index_in_simdgroup;
    const ushort group = simdgroup_index_in_threadgroup;
    const short quad = lane / 4;
    const short sm = (quad & 4) + (lane / 2) % 4;
    const short sn = (quad & 2) * 2 + (lane % 2) * 2;
"""

# (O, 3, 3, C) filters to (64, C, O). One SIMD group transforms one output filter.
_FILTER_SOURCE = (
    _LANE
    + """
    const int C = filters_shape[3];
    const int O = filters_shape[0];
    const size_t filter = (size_t)threadgroup_position_in_grid.x * 4 + group;
    simdgroup_matrix<float, 8, 8> G;
    G.thread_elements()[0] = WINOGRAD_FILTER[sm][sn];
    G.thread_elements()[1] = WINOGRAD_FILTER[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> Gt;
    Gt.thread_elements()[0] = WINOGRAD_FILTER[sn][sm];
    Gt.thread_elements()[1] = WINOGRAD_FILTER[sn + 1][sm];
    const device T* taps = filters + filter * 9 * C;
    const size_t first = (size_t)(sm * 8 + sn) * C * O + filter;
    const size_t second = (size_t)(sm * 8 + sn + 1) * C * O + filter;
    for (int c = 0; c < C; ++c) {
        simdgroup_matrix<float, 8, 8> g;
        g.thread_elements()[0] = (sm < 3 && sn < 3) ? taps[(sm * 3 + sn) * C + c] : T(0);
        g.thread_elements()[1] =
            (sm < 3 && sn + 1 < 3) ? taps[(sm * 3 + sn + 1) * C + c] : T(0);
        simdgroup_matrix<float, 8, 8> transformed = (G * g) * Gt;
        out[first + (size_t)c * O] = static_cast<T>(transformed.thread_elements()[0]);
        out[second + (size_t)c * O] = static_cast<T>(transformed.thread_elements()[1]);
    }
"""
)


def _input_source(read: _Read) -> str:
    """(N, H, W, C) to (64, tiles, C), reading zero outside the image.

    A threadgroup of four SIMD groups owns one 8x8 input tile and each group loads a
    4x4 quadrant. ``normalized`` reads the tensor before instance normalization and
    normalizes each value on the way in; ``blended`` divides each value by the summed
    window weights of its pixel.
    """
    stored = "image[((size_t)y * W + x) * C + base + lane]"
    load = {
        "stored": stored,
        "normalized": f"normalize({stored}, stat)",
        "blended": f"{stored} / {_WEIGHT}",
    }[read]
    source = """
    const int H = inp_shape[1];
    const int W = inp_shape[2];
    const int C = inp_shape[3];
    const uint3 tile = threadgroup_position_in_grid;
    const uint3 grid = threadgroups_per_grid;
    const size_t tiles = (size_t)grid.x * grid.y * grid.z;
    const size_t tile_index = ((size_t)tile.z * grid.y + tile.y) * grid.x + tile.x;
    simdgroup_matrix<float, 8, 8> B;
    B.thread_elements()[0] = WINOGRAD_INPUT[sm][sn];
    B.thread_elements()[1] = WINOGRAD_INPUT[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> Bt;
    Bt.thread_elements()[0] = WINOGRAD_INPUT[sn][sm];
    Bt.thread_elements()[1] = WINOGRAD_INPUT[sn + 1][sm];
    const int kh = 4 * (group / 2);
    const int kw = 4 * (group % 2);
    const int y0 = 6 * (int)tile.y - 1 + kh;
    const int x0 = 6 * (int)tile.x - 1 + kw;
    const device T* image = inp + (size_t)tile.z * H * W * C;
    device T* first = out + ((size_t)(sm * 8 + sn) * tiles + tile_index) * C;
    device T* second = out + ((size_t)(sm * 8 + sn + 1) * tiles + tile_index) * C;
    threadgroup T shared[8][8][32];
    for (int base = 0; base < C; base += 32) {
        STATISTICS
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 4; ++w) {
                const int y = y0 + h;
                const int x = x0 + w;
                const bool inside = (uint)y < (uint)H && (uint)x < (uint)W;
                T value = T(0);
                if (inside) {
                    value = LOAD;
                }
                shared[kh + h][kw + w][lane] = value;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = group; c < 32; c += 4) {
            simdgroup_matrix<float, 8, 8> I;
            I.thread_elements()[0] = shared[sm][sn][c];
            I.thread_elements()[1] = shared[sm][sn + 1][c];
            simdgroup_matrix<float, 8, 8> transformed = (Bt * I) * B;
            first[base + c] = static_cast<T>(transformed.thread_elements()[0]);
            second[base + c] = static_cast<T>(transformed.thread_elements()[1]);
        }
    }
"""
    return _LANE + source.replace(
        "STATISTICS", _STATISTICS if read == "normalized" else ""
    ).replace("LOAD", load)


def _output_source(residual: _Read | None) -> str:
    """(64, tiles, O) products to (N, H, W, O); each SIMD group writes a 3x3 quadrant.

    A ``residual`` adds a bias and then the convolution's own input, read from the
    ``residual`` tensor the way the input transform read it.
    """
    value = "shared[kh + h][kw + w][lane]"
    statistics = _STATISTICS if residual == "normalized" else ""
    if residual is not None:
        added = {
            "stored": "residual[offset]",
            "normalized": "normalize(residual[offset], stat)",
            "blended": f"residual[offset] / {_WEIGHT}",
        }[residual]
        # Two sums, each rounded to T, like the elementwise (conv + bias) + residual.
        value = f"static_cast<T>(static_cast<T>({value} + bias[base + lane]) + {added})"
    return (
        _LANE
        + f"""
    const int H = image_shape[0];
    const int W = image_shape[1];
    const int O = products_shape[2];
    const uint3 tile = threadgroup_position_in_grid;
    const uint3 grid = threadgroups_per_grid;
    const size_t tiles = (size_t)grid.x * grid.y * grid.z;
    const size_t tile_index = ((size_t)tile.z * grid.y + tile.y) * grid.x + tile.x;
    simdgroup_matrix<float, 8, 8> A;
    A.thread_elements()[0] = WINOGRAD_OUTPUT[sm][sn];
    A.thread_elements()[1] = WINOGRAD_OUTPUT[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> At;
    At.thread_elements()[0] = WINOGRAD_OUTPUT[sn][sm];
    At.thread_elements()[1] = WINOGRAD_OUTPUT[sn + 1][sm];
    const int kh = 3 * (group / 2);
    const int kw = 3 * (group % 2);
    const device T* first = products + ((size_t)(sm * 8 + sn) * tiles + tile_index) * O;
    const device T* second =
        products + ((size_t)(sm * 8 + sn + 1) * tiles + tile_index) * O;
    threadgroup T shared[6][6][32];
    for (int base = 0; base < O; base += 32) {{
        {statistics}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = group; c < 32; c += 4) {{
            simdgroup_matrix<float, 8, 8> M;
            M.thread_elements()[0] = first[base + c];
            M.thread_elements()[1] = second[base + c];
            simdgroup_matrix<float, 8, 8> restored = (At * (M * A));
            if (sm < 6 && sn < 6) {{
                shared[sm][sn][c] = static_cast<T>(restored.thread_elements()[0]);
            }}
            if (sm < 6 && sn + 1 < 6) {{
                shared[sm][sn + 1][c] = static_cast<T>(restored.thread_elements()[1]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < 3; ++h) {{
            for (int w = 0; w < 3; ++w) {{
                const int y = 6 * (int)tile.y + kh + h;
                const int x = 6 * (int)tile.x + kw + w;
                if (y < H && x < W) {{
                    const size_t offset =
                        (((size_t)tile.z * H + y) * W + x) * O + base + lane;
                    out[offset] = {value};
                }}
            }}
        }}
    }}
"""
    )


def uses_winograd(batch: int, height: int, width: int, c_in: int, c_out: int) -> bool:
    """Return whether MLX 0.32.5 runs this 3x3, stride-1 convolution through Winograd."""
    return (
        batch * height * width >= 4096
        and c_in + c_out >= 256
        and c_in % 32 == 0
        and c_out % 32 == 0
    )


class WinogradConv:
    """3x3, stride-1, zero-padded convolution on channel-last float16 or float32 arrays."""

    def __init__(self, mx: MlxRuntime) -> None:
        self._mx = mx
        self._filter_kernel = mx.fast.metal_kernel(
            name="winograd_filter_transform",
            input_names=["filters"],
            output_names=["out"],
            source=_FILTER_SOURCE,
            header=_HEADER,
        )
        self._input_kernel = mx.fast.metal_kernel(
            name="winograd_input_transform",
            input_names=["inp"],
            output_names=["out"],
            source=_input_source("stored"),
            header=_HEADER,
        )
        self._normalized_input_kernel = mx.fast.metal_kernel(
            name="winograd_input_transform_normalized",
            input_names=["inp", "statistics"],
            output_names=["out"],
            source=_input_source("normalized"),
            header=_HEADER,
        )
        self._output_kernel = mx.fast.metal_kernel(
            name="winograd_output_transform",
            input_names=["products", "image_shape"],
            output_names=["out"],
            source=_output_source(None),
            header=_HEADER,
        )
        self._normalized_output_kernel = mx.fast.metal_kernel(
            name="winograd_output_transform_bias_normalized_residual",
            input_names=["products", "image_shape", "bias", "residual", "statistics"],
            output_names=["out"],
            source=_output_source("normalized"),
            header=_HEADER,
        )
        self._blended_input_kernel = mx.fast.metal_kernel(
            name="winograd_input_transform_blended",
            input_names=["inp", "weights"],
            output_names=["out"],
            source=_input_source("blended"),
            header=_HEADER,
        )
        self._blended_output_kernel = mx.fast.metal_kernel(
            name="winograd_output_transform_bias_blended_residual",
            input_names=["products", "image_shape", "bias", "residual", "weights"],
            output_names=["out"],
            source=_output_source("blended"),
            header=_HEADER,
        )

    def prepare(self, filters: array) -> array:
        """Transform ``(O, 3, 3, C)`` filters to the ``(64, C, O)`` layout of :meth:`__call__`.

        ``O`` must be a multiple of four. The result is lazy; evaluate it once and reuse it.
        """
        c_out, _, _, c_in = (int(size) for size in filters.shape)
        return self._filter_kernel(
            inputs=[filters],
            template=[("T", filters.dtype)],
            grid=(32 * (c_out // 4), 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(64, c_in, c_out)],
            output_dtypes=[filters.dtype],
        )[0]

    def __call__(self, x: array, prepared: array) -> array:
        """Convolve ``(N, H, W, C)`` with prepared filters and return ``(N, H, W, O)``.

        ``C`` and ``O`` must be multiples of 32 and both arrays must share one floating
        dtype.
        """
        batch, height, width, c_in = (int(size) for size in x.shape)
        tiles_h = -(-height // 6)
        tiles_w = -(-width // 6)
        grid = (32 * tiles_w, 2 * tiles_h, 2 * batch)
        threadgroup = (32, 2, 2)
        encoded = self._input_kernel(
            inputs=[x],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(64, batch * tiles_h * tiles_w, c_in)],
            output_dtypes=[x.dtype],
        )[0]
        products = self._mx.matmul(encoded, prepared)
        image_shape = self._mx.array([height, width], dtype=self._mx.int32)
        return self._output_kernel(
            inputs=[products, image_shape],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(batch, height, width, int(prepared.shape[2]))],
            output_dtypes=[x.dtype],
        )[0]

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
        encoded = self._normalized_input_kernel(
            inputs=[raw, statistics],
            template=[("T", raw.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(64, batch * tiles_h * tiles_w, channels)],
            output_dtypes=[raw.dtype],
        )[0]
        products = self._mx.matmul(encoded, prepared)
        image_shape = self._mx.array([height, width], dtype=self._mx.int32)
        return self._normalized_output_kernel(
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
        encoded = self._blended_input_kernel(
            inputs=[blend, weights],
            template=[("T", blend.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(64, batch * tiles_h * tiles_w, channels)],
            output_dtypes=[blend.dtype],
        )[0]
        products = self._mx.matmul(encoded, prepared)
        image_shape = self._mx.array([height, width], dtype=self._mx.int32)
        return self._blended_output_kernel(
            inputs=[products, image_shape, bias, blend, weights],
            template=[("T", blend.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(batch, height, width, channels)],
            output_dtypes=[blend.dtype],
        )[0]
