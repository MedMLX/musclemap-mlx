"""Metal kernel tests for MuscleMap InstanceNorm, fast-fp16 deconv, and pipeline."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from medmlx_core.typing import MlxRuntime

from musclemap_mlx.config import ModelSpec, default_spec, expected_parameters
from musclemap_mlx.network import MuscleMapUNet, Precision
from musclemap_mlx.pipeline import infer_volume
from musclemap_mlx.winograd import WinogradConv, uses_winograd

if TYPE_CHECKING:
    from mlx.core import array

pytestmark = [pytest.mark.metal]

type Float32Array = npt.NDArray[np.float32]


def _make_seeded_network(
    mx: MlxRuntime,
    *,
    precision: Precision,
    seed: int = 1234,
    spec: ModelSpec | None = None,
) -> MuscleMapUNet:
    resolved = default_spec() if spec is None else spec
    inventory = expected_parameters(resolved)
    rng = np.random.default_rng(seed)
    weights = {
        name: mx.array((rng.standard_normal(shape) * 0.02).astype(np.float32))
        for name, shape in inventory.shapes.items()
    }
    mx.eval(list(weights.values()))
    return MuscleMapUNet(weights, resolved, inventory, mx=mx, precision=precision)


def test_instnorm_large_offset_avoids_cancellation(mx: MlxRuntime) -> None:
    """Fused Metal InstanceNorm must remain invariant under a large DC offset."""
    spec = default_spec()
    inventory = expected_parameters(spec)
    rng = np.random.default_rng(7)
    raw_weights: dict[str, Float32Array] = {
        name: (rng.standard_normal(shape) * 0.02).astype(np.float32)
        for name, shape in inventory.shapes.items()
    }
    # Pass the input directly into model.0.conv.unit0's 64-channel InstanceNorm
    # and zero out the skip residual so unit0's norm determines DC invariance.
    first_conv = np.zeros(inventory.shapes["model.0.conv.unit0.conv.weight"], dtype=np.float32)
    first_conv[:, 0, 1, 1] = 1.0
    raw_weights["model.0.conv.unit0.conv.weight"] = first_conv
    raw_weights["model.0.conv.unit0.conv.bias"] = np.zeros((64,), dtype=np.float32)
    raw_weights["model.0.residual.weight"] = np.zeros(
        inventory.shapes["model.0.residual.weight"], dtype=np.float32
    )
    raw_weights["model.0.residual.bias"] = np.zeros((64,), dtype=np.float32)
    weights = {name: mx.array(value) for name, value in raw_weights.items()}
    mx.eval(list(weights.values()))
    network = MuscleMapUNet(weights, spec, inventory, mx=mx, precision="source-fp32")

    # Use exact float32 addition/subtraction of 1e4 so fluctuations match bit for bit.
    noise = (rng.standard_normal((1, 32, 32, 1)) * 0.01).astype(np.float32)
    shifted = np.float32(1e4) + noise
    zero_centered = shifted - np.float32(1e4)

    out_shifted_mx = network.forward_nhwc(mx.array(shifted))
    out_zero_mx = network.forward_nhwc(mx.array(zero_centered))
    mx.eval(out_shifted_mx, out_zero_mx)
    out_shifted = np.asarray(out_shifted_mx, dtype=np.float32)
    out_zero = np.asarray(out_zero_mx, dtype=np.float32)
    assert np.isfinite(out_shifted).all()
    np.testing.assert_allclose(out_shifted, out_zero, atol=1e-4, rtol=1e-4)


def test_unaligned_channels_and_small_spatial_sizes(mx: MlxRuntime) -> None:
    """Odd vec4 channel counts (C4 not divisible by tg_x) and HW < 32 stay finite and consistent."""
    unaligned_spec = replace(default_spec(), channels=(68, 136, 272, 544, 1088))
    net32 = _make_seeded_network(mx, precision="source-fp32", seed=19, spec=unaligned_spec)
    net16 = _make_seeded_network(mx, precision="fast-fp16", seed=19, spec=unaligned_spec)

    rng = np.random.default_rng(19)
    # 16x16 input exercises 8x8 (C=68), 4x4 (C=136), 2x2 (C=272), and 1x1 (C=544/1088).
    x = rng.standard_normal((2, 16, 16, 1)).astype(np.float32)
    out32_mx = net32.forward_nhwc_padded(mx.array(x))
    out16_mx = net16.forward_nhwc_padded(mx.array(x))
    mx.eval(out32_mx, out16_mx)

    out32 = np.asarray(out32_mx, dtype=np.float32)
    out16 = np.asarray(out16_mx, dtype=np.float32)
    assert out32.shape == out16.shape == (2, 16, 16, 128)
    assert np.isfinite(out32).all() and np.isfinite(out16).all()
    np.testing.assert_allclose(out16, out32, atol=2.5e-2, rtol=2.5e-2)


def test_fast_fp16_network_matches_source_fp32(mx: MlxRuntime) -> None:
    """FP16 matmul+col2im_s2_vec4 decoder and fused InstanceNorm track source-fp32."""
    net32 = _make_seeded_network(mx, precision="source-fp32", seed=42)
    net16 = _make_seeded_network(mx, precision="fast-fp16", seed=42)

    rng = np.random.default_rng(99)
    nchw_np = rng.standard_normal((1, 1, 64, 64)).astype(np.float32)
    out32_mx = net32(mx.array(nchw_np))
    out16_mx = net16(mx.array(nchw_np))
    nhwc_np = rng.standard_normal((2, 64, 64, 1)).astype(np.float32)
    pad32_mx = net32.forward_nhwc_padded(mx.array(nhwc_np))
    pad16_mx = net16.forward_nhwc_padded(mx.array(nhwc_np))
    mx.eval(out32_mx, out16_mx, pad32_mx, pad16_mx)

    out32 = np.asarray(out32_mx, dtype=np.float32)
    out16 = np.asarray(out16_mx, dtype=np.float32)
    pad32 = np.asarray(pad32_mx, dtype=np.float32)
    pad16 = np.asarray(pad16_mx, dtype=np.float32)
    assert out16.shape == (1, 114, 64, 64)
    assert pad16.shape == (2, 64, 64, 128)
    assert np.isfinite(out16).all() and np.isfinite(pad16).all()
    np.testing.assert_allclose(out16, out32, atol=5e-2, rtol=5e-2)
    np.testing.assert_allclose(pad16, pad32, atol=5e-2, rtol=5e-2)


def test_fast_fp16_pipeline_runs_single_multi_window_and_oblique(mx: MlxRuntime) -> None:
    """Exercise single-window, multi-window extract/blend/argmax, and oblique fallback."""
    spec = default_spec()
    net32 = _make_seeded_network(mx, precision="source-fp32", seed=314)
    net16 = _make_seeded_network(mx, precision="fast-fp16", seed=314)
    valid_labels = set(spec.class_labels)

    def synthetic_volume(shape: tuple[int, int, int]) -> Float32Array:
        h, w, d = shape
        ys = np.arange(h, dtype=np.float32)[:, None, None]
        xs = np.arange(w, dtype=np.float32)[None, :, None]
        zs = np.arange(d, dtype=np.float32)[None, None, :]
        mask = (ys > 8) & (ys < h - 8) & (xs > 8) & (xs < w - 8)
        pattern = (
            1.0
            + 0.05 * np.sin((ys - h // 2) * 0.2)
            + 0.05 * np.cos((xs - w // 2) * 0.2)
            + 0.01 * zs
        ).astype(np.float32)
        return np.where(mask, pattern, np.float32(0.0)).astype(np.float32)

    # 1. Single-window (<=256) and multi-window (>256: extract/blend/bilinear_argmax).
    for shape, overlap in [((64, 64, 2), 90), ((270, 270, 2), 50)]:
        data = synthetic_volume(shape)
        affine = np.eye(4, dtype=np.float64)
        labels32, chunk32, chunked32 = infer_volume(
            data, affine, spec, net32, chunk_size=2, overlap_percent=overlap
        )
        labels16, chunk16, chunked16 = infer_volume(
            data, affine, spec, net16, chunk_size=2, overlap_percent=overlap
        )
        assert (chunk32, chunked32) == (chunk16, chunked16) == (2, False)
        assert labels32.shape == labels16.shape == shape
        assert labels16.dtype == np.int16
        assert set(np.unique(labels16).tolist()) <= valid_labels
        assert int(np.count_nonzero(labels32 == labels16)) / labels16.size > 0.99

    # 2. Oblique affine exercises the oblique_logits host inverse path.
    oblique_data = synthetic_volume((48, 48, 2))
    theta = math.radians(15.0)
    c, s = math.cos(theta), math.sin(theta)
    oblique_affine = np.array(
        [[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    obl32, _, _ = infer_volume(
        oblique_data, oblique_affine, spec, net32, chunk_size=2, overlap_percent=50
    )
    obl16, _, _ = infer_volume(
        oblique_data, oblique_affine, spec, net16, chunk_size=2, overlap_percent=50
    )
    assert obl16.shape == oblique_data.shape
    assert obl16.dtype == np.int16
    assert set(np.unique(obl16).tolist()) <= valid_labels
    assert int(np.count_nonzero(obl32 == obl16)) / obl16.size > 0.99


def test_classify_bands_match_one_convolution_of_the_slice(mx: MlxRuntime) -> None:
    """A slice wider than one band's tile budget classifies without seams."""
    network = _make_seeded_network(mx, precision="fast-fp16", seed=5)
    rng = np.random.default_rng(5)
    # 200 Winograd tiles per row give bands of 120 rows: two bands and a halo row.
    height, width, channels = 132, 1200, 128
    window_weights = rng.uniform(0.5, 4.0, (height, width)).astype(np.float32)
    features = rng.standard_normal((height, width, channels)).astype(np.float32)
    blend = features * window_weights[:, :, None]
    logits_mx = network.classify(mx.array(blend), mx.array(window_weights))

    pad = channels - network.spec.out_channels
    kernel = mx.pad(
        mx.transpose(network.w["model.2.1.conv.unit0.conv.weight"], (0, 2, 3, 1)),
        [(0, pad), (0, 0), (0, 0), (0, pad)],
    )
    bias = mx.pad(network.w["model.2.1.conv.unit0.conv.bias"], [(0, pad)])
    normalized = mx.array(blend / window_weights[:, :, None])
    expected_mx = (mx.conv2d(normalized[None], kernel, padding=1)[0] + bias) + normalized
    mx.eval(logits_mx, expected_mx)

    # The kernel divides by the window weights itself, so the last bit may differ.
    np.testing.assert_allclose(
        np.asarray(logits_mx, dtype=np.float32),
        np.asarray(expected_mx, dtype=np.float32),
        atol=1e-4,
        rtol=1e-4,
    )


def test_oblique_metal_argmax_matches_cpu_invert_logits(mx: MlxRuntime) -> None:
    """Fused Metal oblique inverse argmax must match CPU spatial_resample + argmax."""
    from medmlx_core.metal_resample import sample_volume
    from medmlx_core.transforms import (
        axis_codes,
        orient,
        resample_plan,
        spacing_grid,
        spatial_resample,
    )

    from musclemap_mlx.geometry import VolumeGeometry

    _ = mx
    spec = default_spec()
    channels = len(spec.class_labels)
    theta = math.radians(15.0)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    original_affine = np.array(
        [
            [0.0, cos_t * 0.9, -sin_t * 1.1, 12.0],
            [-0.9, sin_t * 0.9, cos_t * 1.1, -8.0],
            [2.0, 0.0, 0.0, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    original_shape = (10, 20, 22)
    dummy = np.zeros((1, *original_shape), dtype=np.float32)
    oriented, oriented_affine = orient(dummy, original_affine, "RAS")
    oriented_shape = (int(oriented.shape[1]), int(oriented.shape[2]), int(oriented.shape[3]))
    spaced_affine, spaced_shape = spacing_grid(oriented_affine, oriented_shape, spec.pix_dim)

    crop_start = (2, 1, 1)
    crop_shape = (
        max(1, spaced_shape[0] - 4),
        max(1, spaced_shape[1] - 3),
        max(1, spaced_shape[2] - 2),
    )
    geometry = VolumeGeometry(
        original_shape=original_shape,
        original_affine=original_affine,
        oriented_shape=oriented_shape,
        oriented_affine=oriented_affine,
        spaced_shape=(int(spaced_shape[0]), int(spaced_shape[1]), int(spaced_shape[2])),
        spaced_affine=spaced_affine,
        crop_start=crop_start,
        crop_shape=crop_shape,
        padded_shape=crop_shape,
    )

    rng = np.random.default_rng(2026)
    logits = rng.standard_normal((channels, *crop_shape)).astype(np.float32)

    spaced = np.zeros((channels, *geometry.spaced_shape), dtype=np.float32)
    spaced[
        :,
        crop_start[0] : crop_start[0] + crop_shape[0],
        crop_start[1] : crop_start[1] + crop_shape[1],
        crop_start[2] : crop_start[2] + crop_shape[2],
    ] = logits
    cpu_oriented, _ = spatial_resample(
        spaced,
        geometry.spaced_affine,
        geometry.oriented_affine,
        geometry.oriented_shape,
        mode="bilinear",
        backend="numpy",
    )
    cpu_orig, _ = orient(
        cpu_oriented,
        geometry.oriented_affine,
        axis_codes(geometry.original_affine),
    )
    mapping = np.asarray(spec.class_labels, dtype=np.int16)
    expected = np.ascontiguousarray(
        mapping[np.argmax(cpu_orig, axis=0).astype(np.int16, copy=False)]
    )

    plan = resample_plan(
        geometry.spaced_affine,
        geometry.oriented_affine,
        geometry.spaced_shape,
        geometry.oriented_shape,
    )
    assert plan is not None
    oriented_idx = sample_volume(spaced, plan, mode="bilinear", argmax=True)
    original_idx, out_affine = orient(
        oriented_idx,
        geometry.oriented_affine,
        axis_codes(geometry.original_affine),
    )
    actual = np.ascontiguousarray(mapping[original_idx[0].astype(np.int16, copy=False)])

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(out_affine, original_affine, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
@pytest.mark.parametrize(
    ("batch", "height", "width", "c_in", "c_out"),
    [(2, 64, 64, 128, 128), (1, 70, 62, 160, 96)],
)
def test_winograd_equals_mlx_convolution_bit_for_bit(
    mx: MlxRuntime,
    dtype_name: str,
    batch: int,
    height: int,
    width: int,
    c_in: int,
    c_out: int,
) -> None:
    """The prepared-filter Winograd path returns the values of ``mx.conv2d``.

    Both shapes meet ``uses_winograd``, so MLX runs its own Winograd kernels on them;
    the second has sides that are not multiples of the 6x6 output tile.
    """
    assert uses_winograd(batch, height, width, c_in, c_out)
    dtype = {"float32": mx.float32, "float16": mx.float16}[dtype_name]
    rng = np.random.default_rng(7)

    def random(shape: tuple[int, ...], scale: float = 1.0) -> array:
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(dtype)

    x = random((batch, height, width, c_in))
    filters = random((c_out, 3, 3, c_in), 0.05)

    winograd = WinogradConv(mx)
    actual = winograd(x, winograd.prepare(filters))
    expected = mx.conv2d(x, filters, stride=1, padding=1)
    mx.eval(actual, expected)

    # Widening float16 to float32 is exact, so equality here is equality of the bits.
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float32), np.asarray(expected, dtype=np.float32)
    )
