"""CPU geometry contracts for the MONAI-compatible preprocessing and inversion."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from medmlx_core.volumes import read_monai_volume, read_volume

from musclemap_mlx.config import default_spec
from musclemap_mlx.geometry import (
    axis_aligned_inverse_2d,
    keep_largest_components,
    preprocess,
)

if TYPE_CHECKING:
    from conftest import SaveNifti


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


def test_reader_rectifies_uncoded_qform_like_monai(
    tmp_path: Path, save_nifti: SaveNifti
) -> None:
    """MONAI 1.3.2 replaces an sform that disagrees with pixdim by the stored qform,
    even with qform_code 0 (NiBabel's default), which changes the resampled grid."""
    data, affine = _phantom()
    affine[:3, :3] = np.diag((3.0, 3.0, 3.0))
    path = save_nifti(
        tmp_path / "edited_pixdim.nii",
        data,
        sform=affine,
        sform_code=2,
        qform=affine,
        qform_code=0,
        zooms=(2.5, 2.5, 3.0),
    )
    assert np.array_equal(read_monai_volume(path).affine, read_volume(path).qform)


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
