"""MedMLX declaration and runner for MuscleMap v1.4 whole-body segmentation.

The publisher's checkpoint is a 2D MONAI UNet with one input channel, 114 output
channels and instance-normalized residual stages. The runner reads a 3D NIfTI,
reorients it to RAS, resamples to 1 mm in-plane while keeping the original slice
spacing, normalizes nonzero voxels, crops the positive foreground with a 20-voxel
margin, pads to 256x256, runs 2D slices through the native MLX graph, inverts the
geometry on the logits, takes the channel argmax and restores the original 113
anatomical IDs.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    ModelExecutionError,
)
from medmlx_core.outputs import artifact
from medmlx_core.runtime import import_mlx
from medmlx_core.weights import weights_file, weights_revision

from musclemap_mlx.config import (
    CONFIG_NAME,
    CONVERTED_NAME,
    MODEL_ID,
    ModelSpec,
    default_spec,
    load_model_config,
)

OUTPUT_NAME = "mask.nii.gz"
DEFAULT_OVERLAP_PERCENT = 90
DEFAULT_PRECISION: Literal["source-fp32", "fast-fp16"] = "fast-fp16"
_PRECISIONS = ("source-fp32", "fast-fp16")
_WEIGHTS_HINT = (
    "Run musclemap-mlx download or medmlx setup musclemap, "
    "or pass a folder containing model.safetensors as weights_path."
)

if TYPE_CHECKING:
    import numpy as np
    from medmlx_core.typing import MlxRuntime
    from medmlx_core.volumes import Volume

    from musclemap_mlx.geometry import Int16Array
    from musclemap_mlx.network import MuscleMapUNet, Precision

_SPEC = default_spec()
MODEL: ModelDeclaration = {
    "id": MODEL_ID,
    "label": "MuscleMap v1.4 whole-body",
    "task": "segmentation",
    "run": "musclemap_mlx.medmlx:run",
    "validate_arguments": "musclemap_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "musclemap_mlx.medmlx:estimate_peak_bytes",
    "cohort": "musclemap_mlx.medmlx:load_model",
    "input_requirements": [
        {"images": {"image_path": {"modality": "MRI"}}},
        {"images": {"image_path": {"modality": "CT"}}},
    ],
    "summary": (
        "Segment 113 skeletal muscle and bone structures in whole-body MRI or CT with the "
        "contrast-agnostic MuscleMap v1.4 2D MONAI UNet."
    ),
    "peak_memory_gb": 2.4,
    "setup_supported": True,
    "labels": {str(item["value"]): str(item["name"]) for item in _SPEC.label_details},
    "example_arguments": {
        "image_path": "mri.nii.gz",
        "output_dir": "musclemap_out",
    },
}


def _check_chunking(chunk_size: int | None, overlap_percent: int) -> None:
    if isinstance(cast(object, chunk_size), bool) or (
        chunk_size is not None
        and (not isinstance(cast(object, chunk_size), int) or chunk_size < 1)
    ):
        raise InvalidInputError("chunk_size must be a positive integer or omitted")
    if isinstance(cast(object, overlap_percent), bool) or not isinstance(
        cast(object, overlap_percent), int
    ):
        raise InvalidInputError("overlap_percent must be an integer in [0, 99]")
    if not 0 <= overlap_percent < 100:
        raise InvalidInputError("overlap_percent must be in [0, 99]")


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Budget the active chunk on the 1 mm in-plane grid, retaining source depth."""
    if len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape, spacing = images[0]["shape"], images[0]["spacing_mm"]
    if len(shape) != 3 or not spacing or len(spacing) != 3:
        return None
    extent = [n * mm for n, mm in zip(shape, spacing, strict=True)]
    if not all(math.isfinite(x) and 0 < x < 2**31 for x in extent):
        return None
    chunk = arguments.get("chunk_size")
    if chunk is None:
        chunk = 8
    if type(chunk) is not int or chunk < 1:
        return None
    x, y = (max(256, math.ceil(n)) for n in extent[:2])
    # The measured eight-slice run uses a 543 x 543 x 567 CT at 1.5 mm.
    # Allow for 114 output channels in larger chunks before foreground cropping.
    extra = max(0, x * y * min(chunk, shape[2]) - 815 * 815 * 8)
    baseline = 4_400_000_000 if arguments.get("precision") == "source-fp32" else 2_400_000_000
    return baseline + 4 * 114 * extra


def validate_arguments(
    *, chunk_size: int | None, overlap_percent: int, precision: str, **_: object,
) -> None:
    """Validate axial chunking and arithmetic before reading the volume."""
    _check_chunking(chunk_size, overlap_percent)
    _check_precision(precision)


def run(
    *,
    image_path: str | os.PathLike[str],
    weights_path: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str],
    chunk_size: int | None = None,
    overlap_percent: int = DEFAULT_OVERLAP_PERCENT,
    precision: Literal["source-fp32", "fast-fp16"] = DEFAULT_PRECISION,
    overwrite: bool = False,
) -> dict[str, object]:
    """Segment one whole-body MRI or CT volume with MuscleMap v1.4.

    The input is reoriented to RAS, resampled to 1 mm in the first two axes while
    keeping the source slice spacing, nonzero-normalized, cropped to the positive
    foreground with a 20-voxel margin and padded to at least 256x256x1. Each axial
    slice runs through the 114-channel native MLX UNet with 90% Gaussian window
    overlap by default. Logits are resampled back to the reader grid before argmax,
    and the largest 6-connected component of each anatomical label is kept. The
    output uses the original 113 anatomical IDs, not channel indices. To segment
    several volumes with one loaded network, use :func:`load_model`.

    Args:
        image_path: 3D NIfTI (``.nii`` or ``.nii.gz``). Meter and micron headers
            are converted to millimeters. MR or CT contrast is accepted; the model
            is contrast-agnostic. Header slope and intercept are applied on read.
        weights_path: Local folder containing ``model.safetensors``, or omitted
            to download the pinned MedMLX bundle once and reuse its cache.
        output_dir: Destination folder for ``mask.nii.gz``. Created only after
            validation.
        chunk_size: Positive number of axial slices processed per independent
            preprocessing/inference pass, or ``None`` for the conservative
            eight-slice default. A value at least the volume depth runs one pass.
        overlap_percent: Gaussian slice-window overlap in ``[0, 100)``; default 90,
            matching the publisher's inference configuration.
        precision: ``"fast-fp16"`` (default: FP16 network inference with FP32
            instance-norm statistics and Gaussian blending) or ``"source-fp32"``
            (FP32 throughout, exact upstream parity).
        overwrite: Replace an existing ``mask.nii.gz`` when true. Input aliases are
            always refused.

    Returns:
        ``{"outputs": {"mask": absolute path}, "artifacts": {"mask": ...},
        "details": {...}}``. The ``mask`` artifact is a ``label_map`` in
        ``image_physical`` space on the ``image_path`` grid, listing the model's
        background and anatomical IDs. Details include the original labels, MLX
        device, peak MLX memory, chunking facts, duration and ``requires_human_review``.

    Raises:
        InvalidInputError: The image, output folder, booleans, chunk size, overlap
            or output collision is invalid.
        AssetNotReadyError: Converted weights are missing or differ from the pinned
            tensor inventory.
        ModelExecutionError: Preprocessing, network execution or output validation
            fails.
        MissingDependencyError: MLX or its Metal device is unavailable.
    """
    started = time.perf_counter()
    source = _source(image_path, chunk_size, overlap_percent)
    _check_precision(precision)
    mask_path = _mask_target(source, output_dir, overwrite)
    from medmlx_core.volumes import read_monai_volume

    volume = read_monai_volume(source)
    weights = weights_file(MODEL_ID, weights_path, CONVERTED_NAME)
    spec = _load_spec(weights)
    mx = import_mlx()
    mx.reset_peak_memory()
    network = _load_network(weights, spec, precision)
    return _segment(
        network, mx, spec, volume, mask_path,
        chunk_size=chunk_size, overlap_percent=overlap_percent, precision=precision,
        revision=weights_revision(weights.parent), started=started,
    )


class MuscleMapModel:
    """One loaded MuscleMap network reused for serial volumes until :meth:`close`.

    Weight admission and network construction happen once, for one ``precision``;
    each :meth:`run` call then has the one-shot :func:`run` contract for one volume.
    The model owns only the network: volumes, logits and masks belong to each call,
    and MLX's buffer cache is cleared after each call. ``weights_revision`` is read
    at loading.
    """

    def __init__(
        self,
        *,
        weights_path: str | os.PathLike[str] | None = None,
        precision: Literal["source-fp32", "fast-fp16"] = DEFAULT_PRECISION,
    ) -> None:
        """Admit and load the checkpoint, raising like :func:`run`."""
        _check_precision(precision)
        weights = weights_file(MODEL_ID, weights_path, CONVERTED_NAME)
        self._spec = _load_spec(weights)
        self._mx = import_mlx()
        self._precision = precision
        self._revision = weights_revision(weights.parent)
        self._network: MuscleMapUNet | None = _load_network(weights, self._spec, precision)

    def run(
        self,
        *,
        image_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        chunk_size: int | None = None,
        overlap_percent: int = DEFAULT_OVERLAP_PERCENT,
        overwrite: bool = False,
    ) -> dict[str, object]:
        """Segment one volume with the loaded network; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        network = self._network
        if network is None:
            raise RuntimeError("MuscleMap model is closed")
        started = time.perf_counter()
        source = _source(image_path, chunk_size, overlap_percent)
        mask_path = _mask_target(source, output_dir, overwrite)
        try:
            from medmlx_core.volumes import read_monai_volume

            volume = read_monai_volume(source)
            self._mx.reset_peak_memory()
            return _segment(
                network, self._mx, self._spec, volume, mask_path,
                chunk_size=chunk_size, overlap_percent=overlap_percent,
                precision=self._precision, revision=self._revision, started=started,
            )
        finally:
            # Return this case's freed buffers so the next case starts from the
            # resident weights alone, as a one-shot run in a new process would.
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the network; later :meth:`run` calls raise ``RuntimeError``."""
        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> MuscleMapModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *,
    weights_path: str | os.PathLike[str] | None = None,
    precision: Literal["source-fp32", "fast-fp16"] = DEFAULT_PRECISION,
) -> MuscleMapModel:
    """Load MuscleMap once to segment several volumes, or for a MedMLX cohort.

    ``weights_path`` and ``precision`` have their meaning in :func:`run`. Close the
    returned model, or use it as a context manager, to release it.
    """
    return MuscleMapModel(weights_path=weights_path, precision=precision)


def _source(
    image_path: str | os.PathLike[str], chunk_size: int | None, overlap_percent: int
) -> Path:
    """Return the input path after the preflight checks of the per-case arguments."""
    from medmlx_core.files import input_file

    source = input_file("image_path", image_path)
    if not source.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"image_path must be a .nii or .nii.gz file: {source}")
    _check_chunking(chunk_size, overlap_percent)
    return source


def _check_precision(precision: str) -> None:
    """Reject an unknown precision."""
    if precision not in _PRECISIONS:
        raise InvalidInputError(f"precision must be one of {', '.join(_PRECISIONS)}")


def _mask_target(source: Path, output_dir: str | os.PathLike[str], overwrite: bool) -> Path:
    """Return the mask path after the output collision and input alias checks."""
    from medmlx_core.files import output_targets

    return output_targets(
        output_dir, {"mask": OUTPUT_NAME}, overwrite=overwrite, inputs=[source]
    )["mask"]


def _load_network(weights: Path, spec: ModelSpec, precision: Precision) -> MuscleMapUNet:
    """Build the network from the converted tensors."""
    from musclemap_mlx.weights import load_network

    try:
        return load_network(weights, spec, precision=precision)
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"MuscleMap inference failed: {error}") from error


def _voxel_counts(labels: Int16Array) -> dict[str, int]:
    """Count foreground IDs without converting an entire mask to platform integers."""
    import numpy as np

    counts = np.zeros(max(_SPEC.class_labels) + 1, dtype=np.int64)
    flat = labels.ravel(order="K")
    # Ignore the dominant background bin and bound the intp conversion.
    block = 1 << 19
    for start in range(0, flat.size, block):
        part = flat[start:start + block]
        counts += np.bincount(part[part != 0], minlength=counts.size)
    return {str(i): int(n) for i, n in enumerate(counts) if i and n}


def _segment(
    network: MuscleMapUNet,
    mx: MlxRuntime,
    spec: ModelSpec,
    volume: Volume[np.float32],
    mask_path: Path,
    *,
    chunk_size: int | None,
    overlap_percent: int,
    precision: str,
    revision: str | None,
    started: float,
) -> dict[str, object]:
    """Infer one volume, then write and describe its mask."""
    from medmlx_core.files import publish
    from medmlx_core.transforms import axis_codes

    from musclemap_mlx.geometry import write_mask
    from musclemap_mlx.pipeline import infer_volume

    try:
        labels, chunk_used, chunked = infer_volume(
            volume.data,
            volume.affine,
            spec,
            network,
            chunk_size=chunk_size,
            overlap_percent=overlap_percent,
            source_volume=volume,
        )
        counts = _voxel_counts(labels)
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"MuscleMap inference failed: {error}") from error
    try:
        publish({mask_path: lambda staged: write_mask(staged, labels, volume)})
    except OSError as error:
        raise ModelExecutionError(f"Could not write MuscleMap mask: {error}") from error
    return {
        "outputs": {"mask": mask_path.resolve().as_posix()},
        "artifacts": {
            "mask": artifact(
                kind="label_map",
                coordinate_space="image_physical",
                grid_of="image_path",
                labels=[
                    {"value": int(item["value"]), "name": str(item["name"])}
                    for item in spec.label_details
                ],
            )
        },
        "details": {
            "weights_revision": revision,
            "labels": [dict(item) for item in spec.label_details],
            "voxel_counts": counts,
            "shape": [int(value) for value in labels.shape],
            "dtype": "int16",
            "input_orientation": axis_codes(volume.affine),
            "chunk_size": chunk_used,
            "chunked": chunked,
            "overlap_percent": overlap_percent,
            "precision": precision,
            "mlx_device": str(mx.default_device()),
            "peak_memory_bytes": int(mx.get_peak_memory()),
            "duration_seconds": round(time.perf_counter() - started, 3),
            "requires_human_review": True,
        },
    }


def _load_spec(weights: Path) -> ModelSpec:
    for candidate in (weights.parent / "config.json", weights.parent / CONFIG_NAME):
        if candidate.is_file():
            try:
                return load_model_config(candidate)
            except (OSError, ValueError) as error:
                raise AssetNotReadyError(
                    f"MuscleMap configuration is invalid: {candidate}",
                    reason=str(error),
                    hint=_WEIGHTS_HINT,
                ) from error
    return default_spec()
