"""Recorded MONAI geometry parity, runnable without the GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from musclemap_mlx.config import default_spec
from musclemap_mlx.geometry import preprocess

pytestmark = pytest.mark.oracle

# MONAI resamples in float64 and then reduces nonzero values in float32 with
# ATen's vectorized sum. The raw spacing array is bitwise exact; normalization
# can differ by one float32 reduction ulp on the rotated case.
OBLIQUE_FLOAT32_TOL = 2e-7


def test_preprocess_matches_recorded_monai(reference_dir: Path) -> None:
    with np.load(reference_dir / "preprocess.npz", allow_pickle=False) as fixture:
        data = fixture["input"]
        affine = fixture["loaded_affine"]
        expected = fixture["final"]
        expected_affine = fixture["spacing_affine"]
    prepared = preprocess(data, affine, default_spec())
    assert np.array_equal(prepared.data, expected)
    assert np.allclose(prepared.geometry.spaced_affine, expected_affine, rtol=0.0, atol=1e-12)


def test_oblique_preprocess_matches_recorded_monai(reference_dir: Path) -> None:
    with np.load(reference_dir / "preprocess_oblique.npz", allow_pickle=False) as fixture:
        data = fixture["input"]
        affine = fixture["loaded_affine"]
        expected = fixture["final"]
        expected_spacing = fixture["spacing_data"]
        expected_affine = fixture["spacing_affine"]
    prepared = preprocess(data, affine, default_spec())
    assert np.allclose(prepared.geometry.spaced_affine, expected_affine, rtol=0.0, atol=1e-12)
    # The resampled grid and normalization mask must be exact; the final
    # float32 values admit ATen's reduction-order rounding.
    assert prepared.geometry.spaced_shape == expected_spacing.shape[1:]
    assert np.allclose(prepared.data, expected, rtol=0.0, atol=OBLIQUE_FLOAT32_TOL)
