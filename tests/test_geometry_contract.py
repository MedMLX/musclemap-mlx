"""CPU geometry contracts for the MONAI-compatible preprocessing and inversion."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from musclemap_mlx import pipeline
from musclemap_mlx.config import default_spec
from musclemap_mlx.geometry import (
    PreparedVolume,
    axis_aligned_inverse_2d,
    keep_largest_components,
    preprocess,
)
from musclemap_mlx.network import MuscleMapUNet


def _phantom() -> tuple[np.ndarray, np.ndarray]:
    data = np.zeros((32, 32, 2), dtype=np.float32)
    data[10:22, 11:23, :] = 10.0
    data[15:17, 16:18, :] = -5.0
    return data, np.eye(4, dtype=np.float64)


def test_preprocess_pads_and_tracks_geometry() -> None:
    data, affine = _phantom()
    prepared = preprocess(data, affine, default_spec())
    geometry = prepared.geometry
    assert prepared.data.shape == (1, 256, 256, 2)
    assert geometry.original_shape == (32, 32, 2)
    assert geometry.padded_shape == (256, 256, 2)
    assert geometry.crop_shape[2] == 2
    assert prepared.data.dtype == np.float32
    assert np.isfinite(prepared.data).all()


def test_empty_foreground_is_rejected() -> None:
    with pytest.raises(ValueError, match="no positive foreground"):
        preprocess(np.zeros((16, 16, 2), dtype=np.float32), np.eye(4), default_spec())


def test_axis_aligned_inverse_2d_handles_z_crops() -> None:
    data = np.zeros((32, 32, 6), dtype=np.float32)
    data[10:22, 11:23, 2:4] = 10.0
    affine = np.diag((-1.5, 0.75, 2.5, 1.0))
    prepared = preprocess(data, affine, default_spec())
    geometry = prepared.geometry
    assert geometry.crop_start[2] == 0
    # Use a tighter Z crop to verify axis_aligned_inverse_2d supports Z cropping.
    z_cropped = type(geometry)(
        original_shape=geometry.original_shape,
        original_affine=geometry.original_affine,
        oriented_shape=geometry.oriented_shape,
        oriented_affine=geometry.oriented_affine,
        spaced_shape=geometry.spaced_shape,
        spaced_affine=geometry.spaced_affine,
        crop_start=(geometry.crop_start[0], geometry.crop_start[1], 2),
        crop_shape=(geometry.crop_shape[0], geometry.crop_shape[1], 2),
        padded_shape=(geometry.padded_shape[0], geometry.padded_shape[1], 2),
    )
    inv2d = axis_aligned_inverse_2d(z_cropped)
    assert inv2d is not None
    assert inv2d.crop_start_d == 2
    assert inv2d.crop_d == 2


def test_largest_component_filter_keeps_one_region_per_label() -> None:
    labels = np.zeros((8, 8, 1), dtype=np.int16)
    labels[1:3, 1:3, 0] = 1101
    labels[6:8, 6:8, 0] = 1101
    labels[4:5, 4:5, 0] = 1102
    filtered = keep_largest_components(labels)
    assert int(np.count_nonzero(filtered == 1101)) == 4
    assert int(np.count_nonzero(filtered == 1102)) == 1
    assert filtered.dtype == np.int16


@pytest.mark.parametrize("padding", [0.0, -1024.0])
def test_axial_chunks_preserve_blank_slices_in_any_storage_order(
    monkeypatch: pytest.MonkeyPatch, padding: float
) -> None:
    data = np.full((17, 19, 21), padding, dtype=np.float32)
    data[:, :, :8] = np.arange(17 * 19 * 8, dtype=np.float32).reshape(17, 19, 8)
    data[:, :, 16:] = data[:, :, :5]
    expected = np.ones(data.shape, dtype=np.int16)
    expected[:, :, 8:] = 0
    calls: list[int] = []

    def predict(prepared: PreparedVolume, *_: object) -> np.ndarray:
        height, width, depth = prepared.geometry.oriented_shape
        assert (height, width) == (17, 19)
        calls.append(depth)
        return np.ones(prepared.geometry.original_shape, dtype=np.int16)

    monkeypatch.setattr(pipeline, "_infer_prepared", predict)
    network = cast(MuscleMapUNet, object())
    for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        for direction in (1, -1):
            calls.clear()
            affine = np.diag([1.0, 1.0, 3.0 * direction, 1.0])[:, [*order, 3]]
            stored = data[:, :, ::direction].transpose(order)
            labels, size, chunked = pipeline.infer_volume(stored, affine, default_spec(), network)
            assert (size, chunked) == (8, True)
            assert calls == [8, 5]
            np.testing.assert_array_equal(labels, expected[:, :, ::direction].transpose(order))
    with pytest.raises(ValueError, match="no positive foreground"):
        pipeline.infer_volume(np.full_like(data, padding), np.eye(4), default_spec(), network)


def test_inverse_limits_ignored_displacement_across_the_grid() -> None:
    geometry = preprocess(*_phantom(), default_spec()).geometry
    affine = geometry.oriented_affine.copy()
    affine[0, 1] = 1e-7
    assert axis_aligned_inverse_2d(replace(geometry, oriented_affine=affine)) is not None
    affine[0, 1] = 1e-4
    assert axis_aligned_inverse_2d(replace(geometry, oriented_affine=affine)) is None
