"""Parity and benchmark entry points for the MuscleMap port.

These functions are maintainer tools, not package API. Point benchmark harnesses
at this module with ``PYTHONPATH=scripts`` and the project interpreter. Recorded
MONAI 1.3.2 outputs come from ``scripts/make_reference_fixtures.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from medmlx_core.runtime import import_mlx
from medmlx_core.transforms import axis_codes, orient, spatial_resample

from musclemap_mlx.config import default_spec
from musclemap_mlx.geometry import preprocess
from musclemap_mlx.network import MuscleMapUNet

if TYPE_CHECKING:
    from mlx.core import array

_NETWORK: list[MuscleMapUNet] = []


def reference_dir() -> Path:
    value = os.environ.get("MEDMLX_TEST_REFERENCE")
    if not value:
        raise RuntimeError("Set MEDMLX_TEST_REFERENCE to the recorded MONAI fixture folder")
    return Path(value).expanduser().absolute()


def weights_dir() -> Path:
    value = os.environ.get("MEDMLX_TEST_WEIGHTS")
    if not value:
        raise RuntimeError("Set MEDMLX_TEST_WEIGHTS to a folder containing model.safetensors")
    return Path(value).expanduser().absolute()


def _network() -> MuscleMapUNet:
    if not _NETWORK:
        from musclemap_mlx.config import CONVERTED_NAME
        from musclemap_mlx.weights import load_network

        _NETWORK.append(load_network(weights_dir() / CONVERTED_NAME, default_spec()))
    return _NETWORK[0]


def preprocess_candidate(input_array: np.ndarray) -> np.ndarray:
    with np.load(reference_dir() / "preprocess.npz", allow_pickle=False) as fixture:
        affine = fixture["loaded_affine"]
    return preprocess(input_array, affine, default_spec()).data


def preprocess_reference(input_array: np.ndarray) -> np.ndarray:
    del input_array
    with np.load(reference_dir() / "preprocess.npz", allow_pickle=False) as fixture:
        return fixture["final"]


def inverse_candidate(padded_logits: np.ndarray) -> np.ndarray:
    with np.load(reference_dir() / "preprocess.npz", allow_pickle=False) as fixture:
        data = fixture["input"]
        affine = fixture["loaded_affine"]
    geom = preprocess(data, affine, default_spec()).geometry
    cropped = padded_logits[
        :, : geom.crop_shape[0], : geom.crop_shape[1], : geom.crop_shape[2]
    ]
    spaced = np.zeros((padded_logits.shape[0], *geom.spaced_shape), dtype=np.float32)
    sh, sw, sd = geom.crop_start
    ch, cw, cd = geom.crop_shape
    spaced[:, sh : sh + ch, sw : sw + cw, sd : sd + cd] = cropped
    oriented, _ = spatial_resample(
        spaced, geom.spaced_affine, geom.oriented_affine, geom.oriented_shape
    )
    original, _ = orient(oriented, geom.oriented_affine, axis_codes(geom.original_affine))
    return np.ascontiguousarray(original)


def inverse_reference(padded_logits: np.ndarray) -> np.ndarray:
    del padded_logits
    with np.load(reference_dir() / "inverse.npz", allow_pickle=False) as fixture:
        return fixture["inverted_logits"]


def network_candidate(input_array: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    mx = import_mlx()

    network = _network()
    result = network(mx.array(input_array, dtype=mx.float32))
    mx.eval(result)
    return np.asarray(result, dtype=np.float32)


def network_reference(input_array: np.ndarray) -> np.ndarray:
    del input_array
    with np.load(reference_dir() / "network64.npz", allow_pickle=False) as fixture:
        return fixture["logits"]


def pipeline_candidate(input_array: np.ndarray) -> np.ndarray:
    from musclemap_mlx.pipeline import infer_volume

    with np.load(reference_dir() / "pipeline.npz", allow_pickle=False) as fixture:
        affine = fixture["input_affine"]
    labels, _, _ = infer_volume(
        input_array, affine, default_spec(), _network(), chunk_size=None, overlap_percent=90
    )
    return labels


def pipeline_reference(input_array: np.ndarray) -> np.ndarray:
    del input_array
    with np.load(reference_dir() / "pipeline.npz", allow_pickle=False) as fixture:
        return fixture["labels"]


def chunked_pipeline_candidate(input_array: np.ndarray) -> np.ndarray:
    from musclemap_mlx.pipeline import infer_volume

    with np.load(reference_dir() / "pipeline_chunked.npz", allow_pickle=False) as fixture:
        affine = fixture["input_affine"]
    labels, _, _ = infer_volume(
        input_array, affine, default_spec(), _network(), chunk_size=2, overlap_percent=90
    )
    return labels


def chunked_pipeline_reference(input_array: np.ndarray) -> np.ndarray:
    del input_array
    with np.load(reference_dir() / "pipeline_chunked.npz", allow_pickle=False) as fixture:
        return fixture["labels"]


def window_pipeline_candidate(input_array: np.ndarray) -> np.ndarray:
    from musclemap_mlx.pipeline import infer_volume

    with np.load(reference_dir() / "windows.npz", allow_pickle=False) as fixture:
        affine = fixture["input_affine"]
    labels, _, _ = infer_volume(
        input_array, affine, default_spec(), _network(), chunk_size=None, overlap_percent=90
    )
    return labels


def window_pipeline_reference(input_array: np.ndarray) -> np.ndarray:
    del input_array
    with np.load(reference_dir() / "windows.npz", allow_pickle=False) as fixture:
        return fixture["labels"]


def benchmark_network_256(input_array: array) -> array:
    return _network()(input_array)


def benchmark_pipeline_small(input_array: np.ndarray) -> np.ndarray:
    return pipeline_candidate(input_array)
