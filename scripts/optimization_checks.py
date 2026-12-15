"""Candidate functions for the MuscleMap optimization loop."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from medmlx_core.runtime import import_mlx
from medmlx_core.sliding_window import sliding_window_inference
from medmlx_core.transforms import axis_codes, orient, spatial_resample

from musclemap_mlx.config import CONVERTED_NAME, default_spec
from musclemap_mlx.geometry import VolumeGeometry, keep_largest_components, preprocess
from musclemap_mlx.network import MuscleMapUNet
from musclemap_mlx.pipeline import infer_volume
from musclemap_mlx.weights import load_network

if TYPE_CHECKING:
    from mlx.core import array

_NETWORK: list[MuscleMapUNet] = []
_GEOMETRY: list[VolumeGeometry] = []


def _reference() -> Path:
    return Path(os.environ.get("MEDMLX_TEST_REFERENCE", "build/msk-porting/fixtures"))


def _weights() -> Path:
    return Path(os.environ.get("MEDMLX_TEST_WEIGHTS", "build/msk-porting/weights"))


def network() -> MuscleMapUNet:
    if not _NETWORK:
        _NETWORK.append(load_network(_weights() / CONVERTED_NAME, default_spec()))
    return _NETWORK[0]


def geometry() -> VolumeGeometry:
    if not _GEOMETRY:
        ys, xs = np.mgrid[0:256, 0:256]
        phantom = np.zeros((256, 256, 8), dtype=np.float32)
        phantom[48:208, 48:208, :] = (
            20.0 + 0.2 * ys[48:208, 48:208, None] + 0.1 * xs[48:208, 48:208, None]
        )
        _GEOMETRY.append(preprocess(phantom, np.eye(4, dtype=np.float64), default_spec()).geometry)
    return _GEOMETRY[0]


def network_64(input_array: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    mx = import_mlx()

    result = network()(mx.array(input_array, dtype=mx.float32))
    mx.eval(result)
    return np.asarray(result, dtype=np.float32)


def network_256(input_array: array) -> array:
    return network()(input_array)


def preprocess_large(input_array: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    with np.load(_reference() / "large_oblique.npz", allow_pickle=False) as fixture:
        affine = fixture["input_affine"]
    return preprocess(input_array, affine, default_spec()).data


def pipeline_small(input_array: npt.NDArray[np.float32]) -> npt.NDArray[np.int16]:
    with np.load(_reference() / "pipeline.npz", allow_pickle=False) as fixture:
        affine = fixture["input_affine"]
    labels, _, _ = infer_volume(input_array, affine, default_spec(), network(), chunk_size=None)
    return labels


def pipeline_large(input_array: npt.NDArray[np.float32]) -> npt.NDArray[np.int16]:
    with np.load(_reference() / "large_oblique.npz", allow_pickle=False) as fixture:
        affine = fixture["input_affine"]
    labels, _, _ = infer_volume(input_array, affine, default_spec(), network(), chunk_size=None)
    return labels


def _invert_cpu(
    padded_logits: npt.NDArray[np.float32], geom: VolumeGeometry
) -> npt.NDArray[np.float32]:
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


def inverse_stage(padded_logits: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return _invert_cpu(padded_logits, geometry())


def inverse_labels(padded_logits: npt.NDArray[np.float32]) -> npt.NDArray[np.int16]:
    inverted = _invert_cpu(padded_logits, geometry())
    mapping = np.asarray(default_spec().class_labels, dtype=np.int16)
    return np.ascontiguousarray(mapping[np.argmax(inverted, axis=0).astype(np.int16, copy=False)])


def component_stage(labels: npt.NDArray[np.int16]) -> npt.NDArray[np.int16]:
    return keep_largest_components(labels)


def blend_stage(input_array: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    mx = import_mlx()

    def predictor(window: array) -> array:
        batch = int(window.shape[0])
        return mx.zeros((batch, 114, 256, 256, 1), dtype=mx.float32)

    result = sliding_window_inference(
        input_array[None, None],
        (256, 256, 1),
        1,
        predictor,
        overlap=0.9,
        mode="gaussian",
        sigma_scale=0.125,
        padding_mode="constant",
        cval=0.0,
        sw_device="gpu",
        device="cpu",
        predictor_input="mlx",
    )
    return np.asarray(result[0], dtype=np.float32)
