"""Property-based tests for MuscleMap geometry, publishing, and bug-fix invariants."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Protocol, cast

import nibabel as nib_runtime
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.files import output_targets, publish
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_monai_volume, read_volume, save_nifti
from scipy import ndimage

from musclemap_mlx.config import default_spec, expected_parameters
from musclemap_mlx.geometry import (
    VolumeGeometry,
    axis_aligned_inverse_2d,
    keep_largest_components,
    read_chunk,
    write_mask,
)
from musclemap_mlx.network import MuscleMapUNet
from musclemap_mlx.pipeline import SLICE_ROI, infer_volume


class _Header(Protocol):
    def set_zooms(self, zooms: tuple[float, ...]) -> None: ...

    def set_slope_inter(self, slope: float | None, inter: float | None) -> None: ...


class _NiftiImage(Protocol):
    header: _Header

    def set_qform(self, affine: npt.NDArray[np.float64], code: int) -> None: ...

    def set_sform(self, affine: npt.NDArray[np.float64], code: int) -> None: ...


class _Nibabel(Protocol):
    def Nifti1Image(
        self, dataobj: npt.ArrayLike, affine: npt.NDArray[np.float64]
    ) -> _NiftiImage: ...

    def save(self, img: _NiftiImage, filename: str) -> None: ...


_nib = cast(_Nibabel, nib_runtime)

_SPACING = st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False)
_SHIFT = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)


# --- Commit 25557df: NIfTI header rectification from stored forms --------------------


@settings(max_examples=20, deadline=None)
@given(
    s_zooms=st.tuples(_SPACING, _SPACING, _SPACING),
    q_zooms=st.tuples(_SPACING, _SPACING, _SPACING),
    shift=st.tuples(_SHIFT, _SHIFT, _SHIFT),
    sform_code=st.sampled_from([1, 2]),
    qform_code=st.sampled_from([0, 1, 2]),
)
def test_header_rectification_uses_stored_qform_even_when_uncoded(
    s_zooms: tuple[float, float, float],
    q_zooms: tuple[float, float, float],
    shift: tuple[float, float, float],
    sform_code: int,
    qform_code: int,
) -> None:
    """When sform disagrees with pixdim and qform matches, qform wins even at qform_code=0."""
    # Ensure sform and qform spacings are distinctly different.
    q_distinct = tuple(
        q if abs(q - s) > 0.2 else s + 0.5 for s, q in zip(s_zooms, q_zooms, strict=True)
    )
    sform = np.eye(4, dtype=np.float64)
    sform[:3, :3] = np.diag(s_zooms)
    sform[:3, 3] = shift
    qform = np.eye(4, dtype=np.float64)
    qform[:3, :3] = np.diag(q_distinct)
    qform[:3, 3] = shift

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "rectify.nii"
        image = _nib.Nifti1Image(np.zeros((4, 4, 2), dtype=np.float32), sform)
        image.set_sform(sform, sform_code)
        image.set_qform(qform, qform_code)
        image.header.set_zooms((q_distinct[0], q_distinct[1], q_distinct[2]))
        _nib.save(image, str(path))

        monai_vol = read_monai_volume(path)
        raw_vol = read_volume(path)
        # Stored NIfTI-1 qform rounds through float32 quaternion representation.
        np.testing.assert_allclose(monai_vol.affine, raw_vol.qform, rtol=0.0, atol=1e-6)


# --- Commit ed0aad4: Symlink-safe mask publishing -------------------------------------


@settings(max_examples=20, deadline=None)
@given(
    victim_bytes=st.binary(min_size=1, max_size=64),
    shape=st.tuples(
        st.integers(min_value=2, max_value=6),
        st.integers(min_value=2, max_value=6),
        st.integers(min_value=2, max_value=4),
    ),
    label_id=st.sampled_from([0, 1101, 8222]),
)
def test_publish_write_mask_never_overwrites_symlink_target(
    victim_bytes: bytes,
    shape: tuple[int, int, int],
    label_id: int,
) -> None:
    """Replacing a symlinked mask path preserves the victim file and writes a regular NIfTI."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source_path = root / "image.nii.gz"
        victim = root / "victim.bin"
        victim.write_bytes(victim_bytes)

        affine = np.diag([1.5, 1.5, 2.0, 1.0])
        img = _nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)
        img.set_sform(affine, 1)
        img.set_qform(affine, 2)
        _nib.save(img, str(source_path))
        source = read_monai_volume(source_path)

        out_dir = root / "out"
        out_dir.mkdir()
        target = out_dir / "mask.nii.gz"
        target.symlink_to(victim)

        labels = np.full(shape, label_id, dtype=np.int16)
        checked = output_targets(
            out_dir, {"mask": "mask.nii.gz"}, overwrite=True, inputs=[source_path]
        )["mask"]
        publish({checked: lambda staged: write_mask(staged, labels, source)})

        assert victim.read_bytes() == victim_bytes
        assert not target.is_symlink()
        written = read_volume(target, dtype=None)
        assert written.data.dtype == np.int16
        assert np.array_equal(written.data, labels)
        assert not any(p.name.startswith(".medmlx-staging-") for p in out_dir.iterdir())


# --- Commits 7ac8c52 / c38210d: keep_largest_components (ties + int16 + inplace) ------


def _reference_keep_largest_full(labels: npt.NDArray[np.int16]) -> npt.NDArray[np.int16]:
    """Independent full-volume 6-connected component filter with raster tie breaking."""
    out = np.array(labels, dtype=np.int16, copy=True)
    structure = ndimage.generate_binary_structure(3, 1)
    for label in np.unique(out):
        if int(label) == 0:
            continue
        mask = out == label
        components, count = ndimage.label(mask, structure=structure)
        if int(count) <= 1:
            continue
        sizes = np.bincount(components.ravel())
        keep = int(np.argmax(sizes[1:])) + 1
        out[mask & (components != keep)] = 0
    return out


_LABEL_POOL = st.sampled_from([0, 0, 0, 1, 2, 1101, 8222, -1, -32768, 32767])


@settings(max_examples=50, deadline=None)
@given(
    shape=st.tuples(
        st.integers(min_value=2, max_value=8),
        st.integers(min_value=2, max_value=8),
        st.integers(min_value=2, max_value=6),
    ),
    data=st.data(),
)
def test_keep_largest_components_matches_full_volume_with_ties_and_int16(
    shape: tuple[int, int, int], data: st.DataObject
) -> None:
    """Bounding-box filtering matches full-volume 6-connected raster order for all int16 IDs."""
    count = int(np.prod(shape))
    arr = np.asarray(
        data.draw(st.lists(_LABEL_POOL, min_size=count, max_size=count)),
        dtype=np.int16,
    ).reshape(shape)
    original = arr.copy()
    expected = _reference_keep_largest_full(arr)

    filtered = keep_largest_components(arr, inplace=False)
    assert np.array_equal(arr, original)
    assert filtered.dtype == np.int16
    assert filtered.flags.c_contiguous
    assert np.array_equal(filtered, expected)

    # Idempotence & in-place parity.
    assert np.array_equal(keep_largest_components(filtered, inplace=False), filtered)
    inplace_arr = original.copy()
    inplace_out = keep_largest_components(inplace_arr, inplace=True)
    assert np.array_equal(inplace_out, expected)


@settings(max_examples=30, deadline=None)
@given(
    label=st.sampled_from([1, 1101, 8222, -1, -32768, 32767]),
    comp_size=st.integers(min_value=1, max_value=4),
)
def test_keep_largest_components_breaks_ties_in_raster_order(
    label: int, comp_size: int
) -> None:
    """Equal-size disconnected components retain only the first one in raster order."""
    arr = np.zeros((4, 4, 2 * comp_size + 1), dtype=np.int16)
    arr[0, 0, :comp_size] = label
    arr[3, 3, comp_size + 1 : 2 * comp_size + 1] = label
    filtered = keep_largest_components(arr)
    assert int(np.count_nonzero(filtered == label)) == comp_size
    assert np.all(filtered[0, 0, :comp_size] == label)
    assert np.all(filtered[3, 3, :] == 0)


# --- Live bug fixes: _slice_windows bounds & out_channels guard ----------------------


@settings(max_examples=80, deadline=None)
@given(
    height=st.integers(min_value=1, max_value=600),
    width=st.integers(min_value=1, max_value=600),
    overlap=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
)
def test_slice_windows_never_emit_negative_starts_and_cover_image(
    height: int, width: int, overlap: float
) -> None:
    """slice_windows emits nonnegative in-bounds slices covering every pixel."""
    from musclemap_mlx.pipeline import slice_windows

    windows = slice_windows(height, width, overlap)
    assert windows
    expected_h = min(height, SLICE_ROI)
    expected_w = min(width, SLICE_ROI)
    covered = np.zeros((height, width), dtype=np.bool_)
    for ys, xs in windows:
        assert ys.start is not None and ys.stop is not None
        assert xs.start is not None and xs.stop is not None
        assert 0 <= ys.start < ys.stop <= height
        assert 0 <= xs.start < xs.stop <= width
        assert ys.stop - ys.start == expected_h
        assert xs.stop - xs.start == expected_w
        covered[ys, xs] = True
    assert covered.all()


@pytest.mark.metal
@settings(max_examples=20, deadline=None)
@given(
    bad_channels=st.one_of(
        st.integers(min_value=-16, max_value=0), st.integers(min_value=129, max_value=512)
    )
)
def test_network_guards_out_channels_above_top_padded_channels(
    mx: MlxRuntime, bad_channels: int
) -> None:
    """out_channels outside [1, 128] must raise ValueError, never negative pad."""
    spec = default_spec()
    inventory = expected_parameters(spec)
    bad_spec = replace(spec, out_channels=cast(Literal[114], bad_channels))
    with pytest.raises(ValueError, match="out_channels"):
        MuscleMapUNet({}, bad_spec, inventory, mx=mx)


# --- Optimization invariants: read_chunk in-memory parity & axis_aligned_inverse_2d Z-crop ---


@settings(max_examples=15, deadline=None)
@given(
    dtype=st.sampled_from([np.int16, np.uint16, np.float32]),
    slope=st.sampled_from([1.0, 1.5]),
    inter=st.sampled_from([0.0, -500.0]),
    start=st.integers(min_value=0, max_value=2),
    length=st.integers(min_value=1, max_value=3),
)
def test_read_chunk_in_memory_matches_nibabel_disk_roundtrip(
    dtype: type[np.integer] | type[np.floating],
    slope: float,
    inter: float,
    start: int,
    length: int,
) -> None:
    """In-memory read_chunk matches disk NIfTI serialization + read-back bit-for-bit."""
    depth = 6
    end = min(start + length, depth)
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 1000, size=(8, 8, depth)).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        arr = arr.astype(np.float32)
    affine = np.diag([1.0, 1.0, 3.0, 1.0])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        src_path = root / "src.nii"
        disk_path = root / "disk_chunk.nii"
        img = _nib.Nifti1Image(arr, affine)
        img.header.set_slope_inter(slope, inter)
        _nib.save(img, str(src_path))
        vol = read_monai_volume(src_path)

        mem_chunk = read_chunk(vol, start, end)

        hdr = vol.header.copy()
        disk_img = nib_runtime.Nifti1Image(
            vol.data[..., start:end], hdr.get_best_affine(), hdr
        )
        save_nifti(disk_img, disk_path)
        disk_chunk = read_monai_volume(disk_path)

        assert np.array_equal(mem_chunk.data, disk_chunk.data)
        assert np.array_equal(mem_chunk.affine, disk_chunk.affine)


@settings(max_examples=30, deadline=None)
@given(
    sx=st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    sy=st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    sz=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    depth=st.integers(min_value=4, max_value=24),
    data=st.data(),
)
def test_axis_aligned_inverse_2d_supports_arbitrary_z_crops(
    sx: float, sy: float, sz: float, depth: int, data: st.DataObject
) -> None:
    """Axis-aligned diagonal geometries with Z crops stay on the 2D inverse path."""
    cs_d = data.draw(st.integers(min_value=0, max_value=depth - 1))
    cd = data.draw(st.integers(min_value=1, max_value=depth - cs_d))
    oriented_affine = np.diag([sx, sy, sz, 1.0])
    spaced_affine = np.diag([1.0, 1.0, sz, 1.0])
    oriented_shape = (32, 40, depth)
    spaced_shape = (max(1, round(32 * sx)), max(1, round(40 * sy)), depth)
    geom = VolumeGeometry(
        original_shape=oriented_shape,
        original_affine=oriented_affine,
        oriented_shape=oriented_shape,
        oriented_affine=oriented_affine,
        spaced_shape=spaced_shape,
        spaced_affine=spaced_affine,
        crop_start=(2, 3, cs_d),
        crop_shape=(max(1, spaced_shape[0] - 4), max(1, spaced_shape[1] - 6), cd),
        padded_shape=(256, 256, cd),
    )
    inv2d = axis_aligned_inverse_2d(geom)
    assert inv2d is not None
    assert inv2d.crop_start_d == cs_d
    assert inv2d.crop_d == cd
    assert np.all((inv2d.sx >= 0.0) & (inv2d.sx <= spaced_shape[0] - 1))
    assert np.all((inv2d.sy >= 0.0) & (inv2d.sy <= spaced_shape[1] - 1))


@pytest.mark.metal
def test_axis_aligned_z_crop_metal_pipeline_matches_full_z(
    mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Z-cropped axis-aligned infer_volume stays exact on the 2D path vs 3D resample."""
    spec = default_spec()
    inventory = expected_parameters(spec)
    rng = np.random.default_rng(101)
    weights = {
        name: mx.array((rng.standard_normal(shape) * 0.02).astype(np.float32))
        for name, shape in inventory.shapes.items()
    }
    mx.eval(list(weights.values()))
    net = MuscleMapUNet(weights, spec, inventory, mx=mx, precision="source-fp32")

    # Depth 50 with foreground only on slices [24..26] guarantees Z-cropping (>20 margin on left).
    vol = np.zeros((48, 48, 50), dtype=np.float32)
    vol[10:38, 10:38, 24:26] = 10.0
    vol[18:30, 18:30, 24:26] = 20.0
    affine = np.diag([1.0, 1.0, 2.0, 1.0])

    labels, used, chunked = infer_volume(vol, affine, spec, net, chunk_size=50, overlap_percent=50)
    assert (used, chunked) == (50, False)
    assert labels.shape == vol.shape
    assert labels.dtype == np.int16
    # Slices outside [4..46) are outside the 20-slice Z crop margin and must be background.
    assert np.all(labels[:, :, :4] == 0)
    assert np.all(labels[:, :, 46:] == 0)
    assert set(np.unique(labels).tolist()) <= set(spec.class_labels)

    def _no_inverse(_geometry: object) -> None:
        return None

    monkeypatch.setattr("musclemap_mlx.pipeline.axis_aligned_inverse_2d", _no_inverse)
    labels_3d, _, _ = infer_volume(vol, affine, spec, net, chunk_size=50, overlap_percent=50)
    np.testing.assert_array_equal(labels, labels_3d)
