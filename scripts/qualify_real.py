"""Compare native Metal inference with recorded real-image MONAI 1.3.2 outputs.

Run after recording with make_reference_fixtures.py:

    .venv/bin/python scripts/qualify_real.py \
        --reference build/reference --weights build/converted --output build/parity.json

The existing float32 contract is atol=5e-4, rtol=1e-5 for network and restored
logits. Anatomical masks must match exactly, including component filtering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import numpy.typing as npt
from medmlx_core.runtime import import_mlx
from medmlx_core.sliding_window import sliding_window_inference
from medmlx_core.transforms import axis_codes, orient, spatial_resample

from musclemap_mlx.config import CONVERTED_NAME, ModelSpec, load_model_config
from musclemap_mlx.geometry import (
    VolumeGeometry,
    keep_largest_components,
    preprocess,
)
from musclemap_mlx.weights import load_network

if TYPE_CHECKING:
    from mlx.core import array


class _ErrorMetrics(TypedDict):
    max_absolute_error: float
    mean_absolute_error: float
    allclose: bool
    finite: bool


class _ChunkReport(TypedDict):
    slices: list[int]
    preprocessing_max_absolute_error: float
    network: _ErrorMetrics
    restored_logits: _ErrorMetrics


def _invert_and_discretize(
    logits: npt.NDArray[np.float32], geometry: VolumeGeometry, spec: ModelSpec
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int16]]:
    cropped = logits[
        :, : geometry.crop_shape[0], : geometry.crop_shape[1], : geometry.crop_shape[2]
    ]
    spaced = np.zeros((logits.shape[0], *geometry.spaced_shape), dtype=np.float32)
    sh, sw, sd = geometry.crop_start
    ch, cw, cd = geometry.crop_shape
    spaced[:, sh : sh + ch, sw : sw + cw, sd : sd + cd] = cropped
    oriented, _ = spatial_resample(
        spaced, geometry.spaced_affine, geometry.oriented_affine, geometry.oriented_shape
    )
    original, _ = orient(
        oriented, geometry.oriented_affine, axis_codes(geometry.original_affine)
    )
    inverted = np.ascontiguousarray(original)
    mapping = np.asarray(spec.class_labels, dtype=np.int16)
    labels = np.ascontiguousarray(mapping[np.argmax(inverted, axis=0).astype(np.int16, copy=False)])
    return inverted, labels


def _error(actual: npt.NDArray[np.float32], expected: npt.NDArray[np.float32]) -> _ErrorMetrics:
    difference = np.abs(actual - expected)
    return {
        "max_absolute_error": float(difference.max()),
        "mean_absolute_error": float(difference.mean()),
        "allclose": bool(np.allclose(actual, expected, atol=5e-4, rtol=1e-5)),
        "finite": bool(np.isfinite(actual).all()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.reference / "metadata.json").read_text())
    spec = load_model_config(args.weights / "config.json")
    mx = import_mlx()
    network = load_network(args.weights / CONVERTED_NAME, spec)
    expected = np.asarray(
        np.load(args.reference / "labels.npy", allow_pickle=False), dtype=np.int16
    )
    full = np.zeros(expected.shape, dtype=np.int16)
    chunks: list[_ChunkReport] = []

    def _predict(window: array) -> array:
        return network(window[..., 0])[..., None]

    for path in sorted(args.reference.glob("chunk-*.npz"), key=lambda p: int(p.stem[6:])):
        start = int(path.stem[6:])
        with np.load(path, allow_pickle=False) as fixture:
            prepared = preprocess(fixture["input"], fixture["affine"], spec)
            preprocessing_error = float(np.max(np.abs(prepared.data - fixture["prepared"])))
            prediction = network(mx.array(fixture["network_input"], dtype=mx.float32))
            mx.eval(prediction)
            network_error = _error(
                np.asarray(prediction, dtype=np.float32),
                np.asarray(fixture["network_logits"], dtype=np.float32),
            )
            padded = sliding_window_inference(
                prepared.data[None],
                (256, 256, 1),
                spec.spatial_window_batch_size,
                _predict,
                overlap=0.9,
                mode="gaussian",
                sigma_scale=0.125,
                padding_mode="constant",
                cval=0.0,
                sw_device="gpu",
                device="cpu",
                predictor_input="mlx",
            )
            inverted, labels = _invert_and_discretize(
                np.asarray(padded[0], dtype=np.float32), prepared.geometry, spec
            )
            restored_error = _error(
                inverted, np.asarray(fixture["inverted_logits"], dtype=np.float32)
            )
            end = start + labels.shape[2]
            full[..., start:end] = labels
            chunk_entry: _ChunkReport = {
                "slices": [start, end],
                "preprocessing_max_absolute_error": preprocessing_error,
                "network": network_error,
                "restored_logits": restored_error,
            }
            chunks.append(chunk_entry)
            print(json.dumps(chunk_entry, allow_nan=False), flush=True)
    actual = keep_largest_components(full)
    mismatch = int(np.count_nonzero(actual != expected))
    dice: dict[str, float] = {}
    for label in np.union1d(np.unique(actual), np.unique(expected)):
        if label != 0:
            left, right = actual == label, expected == label
            dice[str(int(label))] = float(
                2 * np.count_nonzero(left & right) / (left.sum() + right.sum())
            )
    passed = mismatch == 0 and all(
        chunk["network"]["allclose"] and chunk["restored_logits"]["allclose"]
        for chunk in chunks
    )
    report: dict[str, object] = {
        "input_name": metadata["input_name"],
        "shape": list(actual.shape),
        "chunks": chunks,
        "mismatched_voxels": mismatch,
        "voxel_agreement": float(np.count_nonzero(actual == expected) / actual.size),
        "dice": dice,
        "foreground_labels": len(dice),
        "mlx_device": str(mx.default_device()),
        "criteria": {"logits_atol": 5e-4, "logits_rtol": 1e-5, "mask_exact": True},
        "passed": passed,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "chunks"},
            allow_nan=False,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
