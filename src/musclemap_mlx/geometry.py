"""NumPy/Metal port of the MuscleMap v1.4 MONAI 1.3.2 image geometry.

The publisher's inference transforms are ``LoadImaged`` -> ``EnsureChannelFirstd``
-> ``Orientationd("RAS")`` -> ``Spacingd([1, 1, -1], bilinear)`` ->
``NormalizeIntensityd(nonzero=True)`` -> ``CropForegroundd(margin=20)`` ->
``SpatialPadd((256, 256, 1), method="end")``. ``Invertd`` reverses the spatial
transforms on the logits with the same bilinear mode before ``argmax``.

NIfTI reading and admission, header correction, orientation, spacing grid,
resampling, foreground cropping and binary component filtering come from
``medmlx_core``.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, cast

import nibabel as nib_runtime
import numpy as np
import numpy.typing as npt
from medmlx_core.postprocess import keep_largest_component
from medmlx_core.transforms import (
    foreground_box,
    orient,
    resample_plan,
    spacing_grid,
)
from medmlx_core.volumes import NiftiHeader, Volume, save_nifti
from nibabel import arraywriters as nib_arraywriters
from nibabel import volumeutils as nib_volumeutils
from scipy import ndimage

from musclemap_mlx.config import (
    CROP_MARGIN,
    PAD_SIZE,
    ModelSpec,
)

type Float32Array = npt.NDArray[np.float32]
type Float64Array = npt.NDArray[np.float64]
type Int16Array = npt.NDArray[np.int16]
type Shape3 = tuple[int, int, int]


class _NiftiImage(Protocol):
    @property
    def header(self) -> object: ...

    @property
    def dataobj(self) -> object: ...

    def set_qform(self, affine: Float64Array, code: int) -> None: ...

    def set_sform(self, affine: Float64Array, code: int) -> None: ...

    def to_filename(self, filename: Path) -> None: ...

    def to_stream(self, io_obj: io.IOBase) -> None: ...

    def set_filename(self, filename: str) -> None: ...


class _Nibabel(Protocol):
    """The nibabel writer calls whose header handling ``write_like`` does not share."""

    def Nifti1Image(
        self, dataobj: npt.ArrayLike, affine: Float64Array, header: NiftiHeader
    ) -> _NiftiImage: ...


class _ScalingHeader(NiftiHeader, Protocol):
    has_data_slope: bool
    has_data_intercept: bool

    def set_slope_inter(self, slope: float | None, inter: float | None = None) -> None: ...

    def get_slope_inter(self) -> tuple[float | None, float | None]: ...


class _ArrayWriter(Protocol):
    def to_fileobj(self, fileobj: io.BytesIO, order: str = "F") -> None: ...


class _ArrayWriters(Protocol):
    def make_array_writer(
        self,
        data: npt.NDArray[np.generic],
        out_dtype: np.dtype[np.generic],
        has_slope: bool,
        has_inter: bool,
    ) -> _ArrayWriter: ...

    def get_slope_inter(self, writer: _ArrayWriter) -> tuple[float | None, float | None]: ...


class _VolumeUtils(Protocol):
    def apply_read_scaling(
        self, arr: npt.NDArray[np.generic], slope: float | None, inter: float | None
    ) -> npt.NDArray[np.generic]: ...


nib = cast(_Nibabel, nib_runtime)

SPATIAL_AXCODES = "RAS"


@dataclass(frozen=True, slots=True)
class VolumeGeometry:
    """Every grid needed to invert the preprocessing back to the reader grid."""

    original_shape: Shape3
    original_affine: Float64Array
    oriented_shape: Shape3
    oriented_affine: Float64Array
    spaced_shape: Shape3
    spaced_affine: Float64Array
    crop_start: Shape3
    crop_shape: Shape3
    padded_shape: Shape3


@dataclass(frozen=True, slots=True)
class PreparedVolume:
    """The padded network input and the geometry that produced it."""

    data: Float32Array
    geometry: VolumeGeometry


class EmptyForegroundError(ValueError):
    """The normalized image contains no positive voxels."""


def preprocess(data: Float32Array, affine: Float64Array, spec: ModelSpec) -> PreparedVolume:
    """Apply the publisher's orientation, spacing, normalization, crop and pad."""
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {data.shape}")
    channel_first = np.ascontiguousarray(data[None], dtype=np.float32)
    original_shape = _shape3(channel_first.shape[1:])

    oriented, oriented_affine = orient(channel_first, affine, SPATIAL_AXCODES)
    oriented_shape = _shape3(oriented.shape[1:])

    spaced_affine, spaced_shape = spacing_grid(oriented_affine, oriented_shape, spec.pix_dim)
    plan = resample_plan(oriented_affine, spaced_affine, oriented_shape, spaced_shape)
    if plan is None:
        spaced = oriented
    else:
        from medmlx_core.metal_resample import sample_volume

        spaced = sample_volume(oriented, plan, mode="bilinear")
    normalized = _normalize_nonzero(spaced)
    crop_start, crop_end = foreground_box(normalized, CROP_MARGIN)
    if any(end <= start for start, end in zip(crop_start, crop_end, strict=True)):
        raise EmptyForegroundError("MuscleMap found no positive foreground after normalization")
    crop_shape = _shape3(
        tuple(end - start for start, end in zip(crop_start, crop_end, strict=True))
    )
    cropped = np.ascontiguousarray(
        normalized[
            :,
            crop_start[0] : crop_end[0],
            crop_start[1] : crop_end[1],
            crop_start[2] : crop_end[2],
        ]
    )
    pad_width = [(0, 0)] + [
        (0, max(PAD_SIZE[index] - cropped.shape[index + 1], 0)) for index in range(3)
    ]
    padded = np.pad(cropped, pad_width, mode="constant").astype(np.float32, copy=False)
    geometry = VolumeGeometry(
        original_shape=original_shape,
        original_affine=affine,
        oriented_shape=oriented_shape,
        oriented_affine=oriented_affine,
        spaced_shape=spaced_shape,
        spaced_affine=spaced_affine,
        crop_start=_shape3(crop_start),
        crop_shape=crop_shape,
        padded_shape=_shape3(padded.shape[1:]),
    )
    return PreparedVolume(data=np.ascontiguousarray(padded), geometry=geometry)


def read_chunk(
    volume: Volume[np.float32], start: int, end: int, *, axis: int = 2
) -> Volume[np.float32]:
    """Slice an axial chunk and apply NiBabel's source-header storage scaling in memory.

    ``mm_util._write_temp_chunk`` writes float32 pixels with the original storage
    dtype, so NiBabel rescales integer images (including their zeros) on read-back.
    This reproduces that quantization and scaling once in memory without disk I/O.
    """
    header = cast(_ScalingHeader, volume.header)
    out_dtype = header.get_data_dtype()
    slope = float(header["scl_slope"].item())
    inter = float(header["scl_inter"].item())
    slab = np.moveaxis(volume.data, axis, 0)[start:end]
    chunk = np.ascontiguousarray(np.moveaxis(slab, 0, axis), dtype=np.float32)
    if (
        out_dtype == np.dtype(np.float32)
        and (np.isnan(slope) or slope in (0.0, 1.0))
        and (np.isnan(inter) or inter == 0.0)
    ):
        return replace(volume, data=chunk)
    arraywriters = cast(_ArrayWriters, nib_arraywriters)
    volumeutils = cast(_VolumeUtils, nib_volumeutils)
    writer = arraywriters.make_array_writer(
        chunk, out_dtype, header.has_data_slope, header.has_data_intercept
    )
    buf = io.BytesIO()
    writer.to_fileobj(buf, order="F")
    raw = np.ndarray(chunk.shape, dtype=out_dtype, buffer=buf.getbuffer(), order="F")
    hdr_copy = cast(_ScalingHeader, header.copy())
    hdr_copy.set_slope_inter(*arraywriters.get_slope_inter(writer))
    s_stored, i_stored = hdr_copy.get_slope_inter()
    scaled = volumeutils.apply_read_scaling(
        raw,
        1.0 if s_stored is None else float(s_stored),
        0.0 if i_stored is None else float(i_stored),
    )
    return replace(volume, data=np.ascontiguousarray(scaled, dtype=np.float32))


@dataclass(frozen=True, slots=True)
class AxisAlignedInverse2D:
    """Separable 1D sample coordinates for axis-aligned 2D bilinear logit inversion."""

    sx: Float64Array
    sy: Float64Array
    crop_start_h: int
    crop_start_w: int
    crop_start_d: int
    crop_h: int
    crop_w: int
    crop_d: int
    oriented_h: int
    oriented_w: int


def axis_aligned_inverse_2d(geometry: VolumeGeometry) -> AxisAlignedInverse2D | None:
    """Return 1D bilinear coordinates when inverse spacing is diagonal with identity Z."""
    inv = np.linalg.solve(geometry.spaced_affine, geometry.oriented_affine)
    # Bound the total displacement ignored by the separable inverse. Float32
    # sforms can introduce tiny cross-axis terms even for a pure rotation.
    separable = np.diag([inv[0, 0], inv[1, 1], 1.0])
    error = np.abs(inv[:3, :3] - separable) @ (np.asarray(geometry.oriented_shape) - 1)
    error[2] += abs(inv[2, 3])
    if (
        not np.all(error < 1e-3)
        or geometry.spaced_shape[2] != geometry.oriented_shape[2]
        or geometry.crop_start[2] < 0
        or geometry.crop_start[2] + geometry.crop_shape[2] > geometry.spaced_shape[2]
    ):
        return None
    oh, ow, _ = geometry.oriented_shape
    sh_s, sw_s, _ = geometry.spaced_shape
    sx = np.clip(
        inv[0, 0] * np.arange(oh, dtype=np.float64) + inv[0, 3],
        0.0,
        float(sh_s - 1),
    )
    sy = np.clip(
        inv[1, 1] * np.arange(ow, dtype=np.float64) + inv[1, 3],
        0.0,
        float(sw_s - 1),
    )
    return AxisAlignedInverse2D(
        sx=sx,
        sy=sy,
        crop_start_h=geometry.crop_start[0],
        crop_start_w=geometry.crop_start[1],
        crop_start_d=geometry.crop_start[2],
        crop_h=geometry.crop_shape[0],
        crop_w=geometry.crop_shape[1],
        crop_d=geometry.crop_shape[2],
        oriented_h=oh,
        oriented_w=ow,
    )


def keep_largest_components(labels: Int16Array, *, inplace: bool = False) -> Int16Array:
    """Keep the largest 6-connected component for every nonzero label.

    This mirrors ``mm_util.connected_chunks(..., connectivity=1)``. Pass
    ``inplace=True`` for a writable mask owned by the caller.
    """
    if labels.ndim != 3:
        raise ValueError(f"Expected a 3D label map, got shape {labels.shape}")
    result = labels if inplace else np.array(labels, dtype=np.int16, copy=True)
    # Every voxel of a label, hence every component, lies in the label's bounding
    # box, and labelling the box visits voxels in the same raster order, so the
    # components, their numbering and the kept one match a full-volume pass. The
    # uint16 view gives each nonzero int16 ID its own find_objects index, with
    # empty entries for absent labels.
    boxes = ndimage.find_objects(result.view(np.uint16))
    for index, box in enumerate(boxes, start=1):
        if box is None:
            continue
        label = index if index < 32768 else index - 65536
        region = result[box]
        mask = region == label
        kept = keep_largest_component(mask, connectivity=1, keep_ties=False)
        region[mask & ~kept] = 0
    return np.ascontiguousarray(result)


def write_mask(path: Path, labels: Int16Array, source: Volume[np.float32]) -> None:
    """Write int16 anatomical IDs on the source grid with its header and units.

    Both forms are stored again from the source header: a coded form keeps its
    matrix and code, an uncoded one is written from the source affine with code 0.
    ``write_like`` keeps the stored forms and pixdim untouched instead, which
    changes the header for files with uncoded forms or pixdim that disagrees with
    the sform.
    """
    header = source.header.copy()
    # NIfTI constructors retain the header dtype even when the array is int16.
    header.set_data_dtype(np.int16)
    affine = source.header.get_best_affine()
    image = nib.Nifti1Image(labels.astype(np.int16, copy=False), affine, header)
    qform = source.header.get_qform() if source.qform_code else affine
    sform = source.header.get_sform() if source.sform_code else affine
    image.set_qform(qform, source.qform_code)
    image.set_sform(sform, source.sform_code)
    save_nifti(image, path)


def _shape3(shape: tuple[int, ...]) -> Shape3:
    if len(shape) != 3:
        raise ValueError(f"Expected three spatial dimensions, got {shape}")
    return (int(shape[0]), int(shape[1]), int(shape[2]))


def _normalize_nonzero(data: Float32Array) -> Float32Array:
    output = np.array(data, dtype=np.float32, copy=True)
    mask = output != 0
    if not bool(mask.any()):
        return output
    values = output[mask]
    mean = np.float32(values.mean(dtype=np.float32))
    deviation = np.float32(values.std(dtype=np.float32, ddof=0))
    if deviation == 0:
        deviation = np.float32(1.0)
    output[mask] = (values - mean) / deviation
    return output
