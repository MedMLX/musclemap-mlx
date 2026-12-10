"""End-to-end MuscleMap v1.4 preprocessing, slice inference and label geometry."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from medmlx_core.sliding_window import compute_importance_map, dense_patch_slices
from medmlx_core.transforms import axis_codes, orient
from medmlx_core.typing import MetalKernel, MlxRuntime
from medmlx_core.volumes import Volume

from musclemap_mlx.config import LEAKY_SLOPE, ModelSpec
from musclemap_mlx.geometry import (
    Float32Array,
    Float64Array,
    Int16Array,
    PreparedVolume,
    axis_aligned_inverse_2d,
    keep_largest_components,
    preprocess,
    read_chunk,
)
from musclemap_mlx.network import MuscleMapUNet

if TYPE_CHECKING:
    from mlx.core import array

AUTO_CHUNK_SLICES = 8
GAUSSIAN_SIGMA_SCALE = 0.125
SLICE_ROI = 256
SW_BATCH_SIZE = 16

_EXTRACT_BATCH_SOURCE = f"""
    uint x = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    if (x >= {SLICE_ROI}u || y >= {SLICE_ROI}u) return;
    uint H = vol_shape[1];
    uint W = vol_shape[2];
    int d = coords[b * 3];
    int y0 = coords[b * 3 + 1];
    int x0 = coords[b * 3 + 2];
    uint sy = (uint)(y0 + (int)y);
    uint sx = (uint)(x0 + (int)x);
    out[(b * {SLICE_ROI}u + y) * {SLICE_ROI}u + x] =
        vol[((size_t)(uint)d * H + sy) * W + sx];
"""


def _blend_source(*, accumulate: bool, features: bool) -> str:
    """Add a batch of Gaussian-weighted ``(B, 256, 256, C)`` windows to one slice.

    ``accumulate`` starts from the slice's running sum ``acc`` instead of zero.
    ``features`` reads the top transposed convolution with its per-channel statistics
    and adds the instance-normalized, activated value in float32 (the arithmetic of the
    fused normalization kernel in ``network.py``) instead of a stored logit.
    """
    shape = "acc_shape" if accumulate else "counts_shape"
    channels = "acc_shape[2]" if accumulate else "patches_shape[3]"
    initial = "acc4[((size_t)y * W + x) * C4 + c4]" if accumulate else "float4(0.0f)"
    acc_pointer = "const device float4* acc4 = (const device float4*)acc;" if accumulate else ""
    value = "float4(p4[idx])"
    if features:
        value = f"""select(v * {LEAKY_SLOPE}f, v, v >= 0.0f)"""
    normalize = (
        """const device float4* stat =
                (const device float4*)statistics + ((size_t)b * C_pad + (size_t)c4 * 4);
            float4 v = ((float4(p4[idx]) + float4(stat[0].x, stat[1].x, stat[2].x, stat[3].x))
                - float4(stat[0].y, stat[1].y, stat[2].y, stat[3].y))
                - float4(stat[0].z, stat[1].z, stat[2].z, stat[3].z);
            v *= float4(stat[0].w, stat[1].w, stat[2].w, stat[3].w);"""
        if features
        else ""
    )
    return f"""
    uint c4 = thread_position_in_grid.x;
    uint x = thread_position_in_grid.y;
    uint y = thread_position_in_grid.z;
    uint H = {shape}[0];
    uint W = {shape}[1];
    uint C_pad = {channels};
    uint C4 = C_pad >> 2;
    if (c4 >= C4 || x >= W || y >= H) return;
    uint B = patches_shape[0];
    {acc_pointer}
    const device vec<T, 4>* p4 = (const device vec<T, 4>*)patches;
    device float4* out4 = (device float4*)out;
    float4 sum = {initial};
    for (uint b = 0; b < B; ++b) {{
        int dy = (int)y - coords[b * 2];
        int dx = (int)x - coords[b * 2 + 1];
        if ((uint)dy < {SLICE_ROI}u && (uint)dx < {SLICE_ROI}u) {{
            float w = weights[(uint)dy * {SLICE_ROI}u + (uint)dx];
            size_t idx =
                ((size_t)(b * {SLICE_ROI}u + (uint)dy) * {SLICE_ROI}u + (uint)dx) * C4 + c4;
            {normalize}
            sum += {value} * w;
        }}
    }}
    out4[((size_t)y * W + x) * C4 + c4] = sum;
"""


_BILINEAR_ARGMAX_SOURCE = """
    uint oy = thread_position_in_grid.x;
    uint ox = thread_position_in_grid.y;
    uint OH = x0_shape[0];
    uint OW = y0_shape[0];
    if (ox >= OH || oy >= OW) return;

    int csh = bounds[0];
    int csw = bounds[1];
    int ch = bounds[2];
    int cw = bounds[3];
    int ix0 = x0[ox] - csh;
    int ix1 = x1[ox] - csh;
    int iy0 = y0[oy] - csw;
    int iy1 = y1[oy] - csw;
    bool vx0 = (ix0 >= 0 && ix0 < ch);
    bool vx1 = (ix1 >= 0 && ix1 < ch);
    bool vy0 = (iy0 >= 0 && iy0 < cw);
    bool vy1 = (iy1 >= 0 && iy1 < cw);
    if ((!vx0 && !vx1) || (!vy0 && !vy1)) {
        out[ox * OW + oy] = class_labels[0];
        return;
    }

    uint W_pad = acc_shape[1];
    uint C_pad = acc_shape[2];
    uint C4 = C_pad >> 2;
    uint C_valid = class_labels_shape[0];
    uint C4_valid = (C_valid + 3u) >> 2;
    float wx_v = wx[ox];
    float wy_v = wy[oy];
    float inv00 = (vx0 && vy0) ? (1.0f / counts[(uint)ix0 * W_pad + (uint)iy0]) : 0.0f;
    float inv01 = (vx0 && vy1) ? (1.0f / counts[(uint)ix0 * W_pad + (uint)iy1]) : 0.0f;
    float inv10 = (vx1 && vy0) ? (1.0f / counts[(uint)ix1 * W_pad + (uint)iy0]) : 0.0f;
    float inv11 = (vx1 && vy1) ? (1.0f / counts[(uint)ix1 * W_pad + (uint)iy1]) : 0.0f;
    float w00 = (1.0f - wx_v) * (1.0f - wy_v) * inv00;
    float w01 = (1.0f - wx_v) * wy_v * inv01;
    float w10 = wx_v * (1.0f - wy_v) * inv10;
    float w11 = wx_v * wy_v * inv11;

    const device vec<T, 4>* acc4 = (const device vec<T, 4>*)acc;
    size_t off00 = (vx0 && vy0) ? (((size_t)(uint)ix0 * W_pad + (uint)iy0) * C4) : 0u;
    size_t off01 = (vx0 && vy1) ? (((size_t)(uint)ix0 * W_pad + (uint)iy1) * C4) : 0u;
    size_t off10 = (vx1 && vy0) ? (((size_t)(uint)ix1 * W_pad + (uint)iy0) * C4) : 0u;
    size_t off11 = (vx1 && vy1) ? (((size_t)(uint)ix1 * W_pad + (uint)iy1) * C4) : 0u;

    float best_val = 0.0f;
    uint best_c = 0u;
    for (uint c4 = 0; c4 < C4_valid; ++c4) {
        float4 v00 = (vx0 && vy0) ? float4(acc4[off00 + c4]) : float4(0.0f);
        float4 v01 = (vx0 && vy1) ? float4(acc4[off01 + c4]) : float4(0.0f);
        float4 v10 = (vx1 && vy0) ? float4(acc4[off10 + c4]) : float4(0.0f);
        float4 v11 = (vx1 && vy1) ? float4(acc4[off11 + c4]) : float4(0.0f);
        float4 val = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
        uint base_c = c4 << 2;
        float vals[4] = {val.x, val.y, val.z, val.w};
        for (uint k = 0; k < 4u; ++k) {
            uint c = base_c + k;
            if (c < C_valid && (c == 0u || vals[k] > best_val)) {
                best_val = vals[k];
                best_c = c;
            }
        }
    }
    out[ox * OW + oy] = class_labels[best_c];
"""


@dataclass(frozen=True, slots=True)
class _MetalKernels:
    extract: MetalKernel
    blend_init: MetalKernel
    blend_add: MetalKernel
    blend_features_init: MetalKernel
    blend_features_add: MetalKernel
    bilinear_argmax: MetalKernel


_KERNEL_CACHE: dict[int, _MetalKernels] = {}


def _kernels(mx: MlxRuntime) -> _MetalKernels:
    key = id(mx)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    created = _MetalKernels(
        extract=mx.fast.metal_kernel(
            name="nhwc_extract_batch",
            input_names=["vol", "coords"],
            output_names=["out"],
            source=_EXTRACT_BATCH_SOURCE,
        ),
        blend_init=mx.fast.metal_kernel(
            name="nhwc_blend_init_vec4",
            input_names=["patches", "weights", "coords", "counts"],
            output_names=["out"],
            source=_blend_source(accumulate=False, features=False),
        ),
        blend_add=mx.fast.metal_kernel(
            name="nhwc_blend_add_vec4",
            input_names=["acc", "patches", "weights", "coords"],
            output_names=["out"],
            source=_blend_source(accumulate=True, features=False),
        ),
        blend_features_init=mx.fast.metal_kernel(
            name="nhwc_blend_features_init_vec4",
            input_names=["patches", "statistics", "weights", "coords", "counts"],
            output_names=["out"],
            source=_blend_source(accumulate=False, features=True),
        ),
        blend_features_add=mx.fast.metal_kernel(
            name="nhwc_blend_features_add_vec4",
            input_names=["acc", "patches", "statistics", "weights", "coords"],
            output_names=["out"],
            source=_blend_source(accumulate=True, features=True),
        ),
        bilinear_argmax=mx.fast.metal_kernel(
            name="nhwc_bilinear_argmax_vec4",
            input_names=[
                "acc", "counts", "x0", "x1", "wx", "y0", "y1", "wy", "class_labels", "bounds",
            ],
            output_names=["out"],
            source=_BILINEAR_ARGMAX_SOURCE,
        ),
    )
    _KERNEL_CACHE[key] = created
    return created


def infer_volume(
    data: Float32Array,
    affine: Float64Array,
    spec: ModelSpec,
    network: MuscleMapUNet,
    *,
    chunk_size: int | None = None,
    overlap_percent: int = 90,
    source_volume: Volume[np.float32] | None = None,
) -> tuple[Int16Array, int, bool]:
    """Segment one reader-grid volume and return labels plus chunking facts.

    ``chunk_size=None`` uses a conservative eight-slice chunk; a value at least
    the volume depth runs one pass. Chunking follows the upstream CLI: each
    chunk is independently preprocessed, inferred, inverted and discretized,
    then the assembled label map gets the largest-component filter.

    Args:
        data: Float32 volume with the reader's storage axes ``(H, W, D)``.
        affine: Reader-grid 4x4 voxel-to-world affine in millimetres.
        spec: Validated publisher model settings.
        network: Native MLX graph loaded from the converted checkpoint.
        chunk_size: Positive number of axial slices per independent pipeline
            call, or ``None`` for the eight-slice default.
        overlap_percent: Slice-window overlap percentage in ``[0, 100)``;
            default 90, the publisher's inference setting.
        source_volume: NIfTI reader metadata for the upstream source-header chunk
            round trip. Array-only callers omit this and retain float32 pixels.

    Returns:
        ``(labels, chunk_size_used, chunked)``. Labels are int16 on the reader
        grid with the original 113 anatomical IDs plus background.

    Raises:
        ValueError: The volume, chunk size, overlap or preprocessing geometry is invalid.
        MissingDependencyError: MLX or its Metal device is unavailable.
        RuntimeError: The inverse geometry or label map fails its shape checks.
    """
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {data.shape}")
    if not 0 <= overlap_percent < 100:
        raise ValueError("overlap_percent must be in [0, 100)")
    depth = int(data.shape[2])
    if chunk_size is not None and (
        isinstance(cast(object, chunk_size), bool)
        or not isinstance(cast(object, chunk_size), int)
        or chunk_size < 1
    ):
        raise ValueError("chunk_size must be a positive integer or None for automatic sizing")
    effective = min(depth, AUTO_CHUNK_SLICES) if chunk_size is None else min(chunk_size, depth)
    overlap = overlap_percent / 100.0
    if effective >= depth:
        prepared = preprocess(data, affine, spec)
        labels = _infer_prepared(prepared, spec, network, overlap)
        return keep_largest_components(labels, inplace=True), effective, False

    def load_chunk(start: int, end: int) -> tuple[Float32Array, Float64Array]:
        assert source_volume is not None
        chunk = read_chunk(source_volume, start, end)
        return chunk.data, chunk.affine

    full = np.zeros(data.shape, dtype=np.int16)
    ranges = [(start, min(start + effective, depth)) for start in range(0, depth, effective)]
    # Prefetch only host NIfTI chunk reads in the worker thread; Metal preprocess() stays on main.
    if source_volume is None:
        for start, end in ranges:
            prepared = preprocess(np.ascontiguousarray(data[..., start:end]), affine, spec)
            labels = _infer_prepared(prepared, spec, network, overlap)
            if labels.shape != (data.shape[0], data.shape[1], end - start):
                raise RuntimeError(
                    "MuscleMap chunk labels do not match the requested slice range"
                )
            full[..., start:end] = labels
    else:
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending: Future[tuple[Float32Array, Float64Array]] = executor.submit(
                load_chunk, *ranges[0]
            )
            for index, (start, end) in enumerate(ranges):
                chunk_data, chunk_affine = pending.result()
                if index + 1 < len(ranges):
                    pending = executor.submit(load_chunk, *ranges[index + 1])
                prepared = preprocess(chunk_data, chunk_affine, spec)
                labels = _infer_prepared(prepared, spec, network, overlap)
                if labels.shape != (data.shape[0], data.shape[1], end - start):
                    raise RuntimeError(
                        "MuscleMap chunk labels do not match the requested slice range"
                    )
                full[..., start:end] = labels
    return keep_largest_components(full, inplace=True), effective, True


def slice_windows(height: int, width: int, overlap: float) -> list[tuple[slice, slice]]:
    """Return 2D sliding-window slices using ``medmlx_core.sliding_window.dense_patch_slices``."""
    step_y = SLICE_ROI if height == SLICE_ROI else max(int(SLICE_ROI * (1 - overlap)), 1)
    step_x = SLICE_ROI if width == SLICE_ROI else max(int(SLICE_ROI * (1 - overlap)), 1)
    windows = dense_patch_slices((height, width), (SLICE_ROI, SLICE_ROI), (step_y, step_x))
    return [(ys, xs) for ys, xs in windows]


def _infer_prepared(
    prepared: PreparedVolume,
    spec: ModelSpec,
    network: MuscleMapUNet,
    overlap: float,
) -> Int16Array:
    mx = network.mx
    kernels = _kernels(mx)
    geometry = prepared.geometry
    h_pad, w_pad, depth = geometry.padded_shape
    channels = spec.out_channels

    windows = slice_windows(h_pad, w_pad, overlap)
    importance = np.asarray(
        compute_importance_map(
            (SLICE_ROI, SLICE_ROI), "gaussian", GAUSSIAN_SIGMA_SCALE, np.float32
        ),
        dtype=np.float32,
    )
    counts_np = np.zeros((h_pad, w_pad), dtype=np.float32)
    for ys, xs in windows:
        counts_np[ys, xs] += importance

    inv2d = axis_aligned_inverse_2d(geometry)
    with mx.stream(mx.gpu):
        # Transpose on device to (D, H_pad, W_pad, 1) without a full host copy.
        dev_chunk = mx.transpose(mx.array(prepared.data, dtype=mx.float32), (3, 1, 2, 0))
        weights_mx = mx.array(importance, dtype=mx.float32)
        counts_mx = mx.array(counts_np, dtype=mx.float32)
        mx.eval(dev_chunk, weights_mx, counts_mx)

        if inv2d is not None:
            x0_np = np.floor(inv2d.sx).astype(np.int32)
            x1_np = np.minimum(x0_np + 1, geometry.spaced_shape[0] - 1).astype(np.int32)
            wx_np = (inv2d.sx - x0_np).astype(np.float32)
            y0_np = np.floor(inv2d.sy).astype(np.int32)
            y1_np = np.minimum(y0_np + 1, geometry.spaced_shape[1] - 1).astype(np.int32)
            wy_np = (inv2d.sy - y0_np).astype(np.float32)
            x0_mx = mx.array(x0_np, dtype=mx.int32)
            x1_mx = mx.array(x1_np, dtype=mx.int32)
            wx_mx = mx.array(wx_np, dtype=mx.float32)
            y0_mx = mx.array(y0_np, dtype=mx.int32)
            y1_mx = mx.array(y1_np, dtype=mx.int32)
            wy_mx = mx.array(wy_np, dtype=mx.float32)
            class_mx = mx.array(spec.class_labels, dtype=mx.uint16)
            bounds_mx = mx.array(
                [inv2d.crop_start_h, inv2d.crop_start_w, inv2d.crop_h, inv2d.crop_w],
                dtype=mx.int32,
            )
            mx.eval(x0_mx, x1_mx, wx_mx, y0_mx, y1_mx, wy_mx, class_mx, bounds_mx)
            oriented_labels = np.zeros(geometry.oriented_shape, dtype=np.int16)
            oblique_logits: Float32Array | None = None
        else:
            x0_mx = x1_mx = wx_mx = y0_mx = y1_mx = wy_mx = class_mx = bounds_mx = None
            oriented_labels = None
            oblique_logits = np.empty((channels, h_pad, w_pad, depth), dtype=np.float32)

        def slice_result_mx(acc: array, slice_counts: array) -> array:
            if inv2d is not None:
                assert (
                    x0_mx is not None
                    and x1_mx is not None
                    and wx_mx is not None
                    and y0_mx is not None
                    and y1_mx is not None
                    and wy_mx is not None
                    and class_mx is not None
                    and bounds_mx is not None
                )
                gx = ((inv2d.oriented_w + 15) // 16) * 16
                gy = ((inv2d.oriented_h + 15) // 16) * 16
                return kernels.bilinear_argmax(
                    inputs=[
                        acc, slice_counts, x0_mx, x1_mx, wx_mx, y0_mx, y1_mx, wy_mx,
                        class_mx, bounds_mx,
                    ],
                    template=[("T", acc.dtype)],
                    grid=(gx, gy, 1),
                    threadgroup=(16, 16, 1),
                    output_shapes=[(inv2d.oriented_h, inv2d.oriented_w)],
                    output_dtypes=[mx.uint16],
                )[0]
            normed = (acc[:, :, :channels] / slice_counts[:, :, None]).astype(mx.float32)
            return mx.transpose(normed, (2, 0, 1))

        def commit_slice(slice_idx: int, out_mx: array) -> None:
            if inv2d is not None:
                assert oriented_labels is not None
                oriented_labels[:, :, inv2d.crop_start_d + slice_idx] = np.asarray(
                    out_mx, dtype=np.int16
                )
            else:
                assert oblique_logits is not None
                oblique_logits[:, :, :, slice_idx] = np.asarray(out_mx, dtype=np.float32)

        if len(windows) == 1 and h_pad == SLICE_ROI and w_pad == SLICE_ROI:
            ones_counts = mx.ones((SLICE_ROI, SLICE_ROI), dtype=mx.float32)
            mx.eval(ones_counts)
            done_single: list[tuple[int, array]] = []
            running: list[array] = []
            try:
                for start in range(0, depth, SW_BATCH_SIZE):
                    end = min(start + SW_BATCH_SIZE, depth)
                    # Keep the network dtype until float32 interpolation.
                    preds = network.forward_nhwc_padded(dev_chunk[start:end])
                    batch_out = [
                        (start + offset, slice_result_mx(preds[offset], ones_counts))
                        for offset in range(end - start)
                    ]
                    running = [item[1] for item in batch_out]
                    mx.async_eval(running)
                    # The previous batch is committed on the host while this one
                    # runs. This one finishes before the next network call, so two
                    # batches never hold their buffers at once.
                    for slice_idx, out_mx in done_single:
                        commit_slice(slice_idx, out_mx)
                    mx.eval(running)
                    done_single = batch_out
                for slice_idx, out_mx in done_single:
                    commit_slice(slice_idx, out_mx)
            finally:
                if running:
                    mx.eval(running)
        else:
            all_coords = np.array(
                [[d, ys.start, xs.start] for d in range(depth) for ys, xs in windows],
                dtype=np.int32,
            )
            remaining = [len(windows)] * depth
            unit_counts = mx.ones((h_pad, w_pad), dtype=mx.float32)
            active_acc: dict[int, array] = {}
            blend_gy = ((w_pad + 7) // 8) * 8

            def blend_batch(batch_start: int) -> list[tuple[int, array]]:
                """Blend one window batch into its slices and return the slices it completes.

                The network output and each accumulator a blend replaces are referenced
                only from here, so they are released once the blends are evaluated,
                before the next network call.
                """
                batch_np = all_coords[batch_start : batch_start + SW_BATCH_SIZE]
                batch_len = int(batch_np.shape[0])
                coords_3d = mx.array(batch_np, dtype=mx.int32)
                patches = kernels.extract(
                    inputs=[dev_chunk, coords_3d],
                    grid=(SLICE_ROI, SLICE_ROI, batch_len),
                    threadgroup=(16, 16, 1),
                    output_shapes=[(batch_len, SLICE_ROI, SLICE_ROI, 1)],
                    output_dtypes=[mx.float32],
                )[0]
                statistics: array | None = None
                if network.blends_features:
                    preds, statistics = network.forward_top_features(patches)
                else:
                    preds = network.forward_nhwc_padded(patches)
                c_pad = int(preds.shape[3])
                c4 = c_pad // 4
                completed: list[tuple[int, array]] = []
                run_start = 0
                while run_start < batch_len:
                    slice_idx = int(batch_np[run_start, 0])
                    run_end = run_start + 1
                    while run_end < batch_len and int(batch_np[run_end, 0]) == slice_idx:
                        run_end += 1
                    sub_coords = mx.array(batch_np[run_start:run_end, 1:3], dtype=mx.int32)
                    window_inputs = [preds[run_start:run_end], weights_mx, sub_coords]
                    if statistics is None:
                        blend_init, blend_add = kernels.blend_init, kernels.blend_add
                    else:
                        blend_init = kernels.blend_features_init
                        blend_add = kernels.blend_features_add
                        window_inputs.insert(1, statistics[run_start:run_end])
                    previous = active_acc.pop(slice_idx, None)
                    if previous is None:
                        blend, blend_inputs = blend_init, [*window_inputs, counts_mx]
                    else:
                        blend, blend_inputs = blend_add, [previous, *window_inputs]
                    acc = blend(
                        inputs=blend_inputs,
                        template=[("T", preds.dtype)],
                        grid=(c4, blend_gy, h_pad),
                        threadgroup=(min(c4, 32), 8, 1),
                        output_shapes=[(h_pad, w_pad, c_pad)],
                        output_dtypes=[mx.float32],
                    )[0]
                    remaining[slice_idx] -= run_end - run_start
                    if remaining[slice_idx] == 0:
                        completed.append((slice_idx, acc))
                    else:
                        active_acc[slice_idx] = acc
                    run_start = run_end
                return completed

            def finish_slice(acc: array) -> array:
                if network.blends_features:
                    # The blend holds weighted features, so the final residual unit
                    # runs here, once for the slice.
                    return slice_result_mx(network.classify(acc, counts_mx), unit_counts)
                return slice_result_mx(acc, counts_mx)

            done_multi: list[tuple[int, array]] = []
            running = []
            try:
                for batch_start in range(0, len(all_coords), SW_BATCH_SIZE):
                    completed = blend_batch(batch_start)
                    running = [acc for _, acc in completed] + list(active_acc.values())
                    mx.async_eval(running)
                    # As above: commit the previous batch during this one, then wait.
                    for slice_idx, out_mx in done_multi:
                        commit_slice(slice_idx, out_mx)
                    mx.eval(running)
                    # Completed slices finish in their own evaluation, after the
                    # network output is released and before the next network call.
                    done_multi = [
                        (slice_idx, finish_slice(acc)) for slice_idx, acc in completed
                    ]
                    del completed
                    running = [item[1] for item in done_multi]
                    if running:
                        mx.eval(running)
                for slice_idx, out_mx in done_multi:
                    commit_slice(slice_idx, out_mx)
            finally:
                if running:
                    mx.eval(running)

    if oriented_labels is not None:
        original, _ = orient(
            oriented_labels[None],
            geometry.oriented_affine,
            axis_codes(geometry.original_affine),
        )
        labels = np.ascontiguousarray(original[0], dtype=np.int16)
    else:
        assert oblique_logits is not None
        from medmlx_core.metal_resample import sample_volume
        from medmlx_core.transforms import channel_argmax, resample_plan

        cropped = oblique_logits[
            :,
            : geometry.crop_shape[0],
            : geometry.crop_shape[1],
            : geometry.crop_shape[2],
        ]
        spaced = np.zeros((channels, *geometry.spaced_shape), dtype=np.float32)
        start_h, start_w, start_d = geometry.crop_start
        size_h, size_w, size_d = geometry.crop_shape
        spaced[
            :,
            start_h : start_h + size_h,
            start_w : start_w + size_w,
            start_d : start_d + size_d,
        ] = cropped
        plan = resample_plan(
            geometry.spaced_affine,
            geometry.oriented_affine,
            geometry.spaced_shape,
            geometry.oriented_shape,
        )
        oriented_idx = (
            channel_argmax(spaced)
            if plan is None
            else sample_volume(spaced, plan, mode="bilinear", argmax=True)
        )
        original_idx, _ = orient(
            oriented_idx,
            geometry.oriented_affine,
            axis_codes(geometry.original_affine),
        )
        mapping = np.asarray(spec.class_labels, dtype=np.int16)
        labels = np.ascontiguousarray(mapping[original_idx[0].astype(np.int16, copy=False)])
    expected = geometry.original_shape
    if tuple(labels.shape) != expected:
        raise RuntimeError(
            f"MuscleMap labels {labels.shape} do not match the reader grid {expected}"
        )
    return labels
