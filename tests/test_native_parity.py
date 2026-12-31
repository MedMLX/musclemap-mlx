"""Native Metal execution against recorded MONAI 1.3.2 outputs."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
from medmlx_core.outputs import validate_outputs
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_monai_volume, read_volume

from musclemap_mlx import medmlx
from musclemap_mlx.config import CONVERTED_NAME, default_spec
from musclemap_mlx.pipeline import infer_volume
from musclemap_mlx.weights import load_network

pytestmark = [pytest.mark.metal, pytest.mark.oracle]


def test_network_64_shapes_and_finiteness(
    mx: MlxRuntime, weights_dir: Path, reference_dir: Path
) -> None:
    with np.load(reference_dir / "network64.npz", allow_pickle=False) as fixture:
        network_input = fixture["input"]
    network = load_network(weights_dir / CONVERTED_NAME, default_spec())
    result = network(mx.array(network_input))
    mx.eval(result)
    logits = cast(npt.NDArray[np.float32], np.asarray(result))
    assert logits.shape == (1, 114, 64, 64)
    assert logits.dtype == np.float32
    assert np.isfinite(logits).all()
    output = Path("build/msk-porting/parity")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "network64_candidate.npz", logits=logits)


@pytest.mark.parametrize(
    ("image", "fixture_name", "key", "chunk", "expected_chunk"),
    [
        ("small", "pipeline", "labels", None, (4, False)),
        ("small", "pipeline_chunked", "labels", 2, (2, True)),
        ("window", "windows", "labels", None, (2, False)),
        ("large_oblique", "large_oblique", "labels_whole", 20, (20, False)),
        ("large_oblique", "large_oblique", "labels_chunked", None, (8, True)),
        ("large_oblique", "large_oblique", "labels_chunked2", 2, (2, True)),
    ],
)
def test_pipeline_matches_monai(
    mx: MlxRuntime, weights_dir: Path, reference_dir: Path, image: str,
    fixture_name: str, key: str, chunk: int | None, expected_chunk: tuple[int, bool],
) -> None:
    network = load_network(weights_dir / CONVERTED_NAME, default_spec())
    volume = read_monai_volume(reference_dir / f"{image}_input.nii.gz")
    labels, used, chunked = infer_volume(
        volume.data, volume.affine, default_spec(), network, chunk_size=chunk
    )
    assert (used, chunked) == expected_chunk
    with np.load(reference_dir / f"{fixture_name}.npz", allow_pickle=False) as fixture:
        assert np.array_equal(labels, fixture[key])
    if key == "labels_chunked2":
        assert np.count_nonzero(labels) > 0


def test_public_runner_writes_the_recorded_mask(
    mx: MlxRuntime, weights_dir: Path, reference_dir: Path, tmp_path: Path
) -> None:
    result = medmlx.run(
        image_path=reference_dir / "small_input.nii.gz",
        weights_path=weights_dir,
        output_dir=tmp_path,
        chunk_size=4,
        overlap_percent=90,
        precision="source-fp32",
    )
    outputs = cast(dict[str, str], result["outputs"])
    _, artifacts = validate_outputs(result)
    assert artifacts["mask"]["kind"] == "label_map"
    assert artifacts["mask"].get("grid_of") == "image_path"
    assert artifacts["mask"].get("labels") == [
        {"value": int(item["value"]), "name": str(item["name"])}
        for item in default_spec().label_details
    ]
    mask = read_volume(Path(outputs["mask"]), dtype=None).data
    with np.load(reference_dir / "pipeline.npz", allow_pickle=False) as fixture:
        expected = fixture["labels"]
    assert np.array_equal(mask, expected)
    details = cast(dict[str, object], result["details"])
    ids, counts = np.unique(expected, return_counts=True)
    assert details["voxel_counts"] == {
        str(int(i)): int(n) for i, n in zip(ids, counts, strict=True) if i != 0
    }
    assert cast(bool, details["chunked"]) is False
    assert cast(int, details["chunk_size"]) == 4
    assert len(cast(list[dict[str, str | int]], details["labels"])) == 114
    assert cast(bool, details["requires_human_review"]) is True
    assert cast(int, details["peak_memory_bytes"]) > 0
    assert cast(float, details["duration_seconds"]) > 0


def test_auto_chunking_is_eight_slices(mx: MlxRuntime, weights_dir: Path) -> None:
    data = np.zeros((64, 64, 10), dtype=np.float32)
    ys, xs = np.mgrid[0:64, 0:64]
    data[20:44, 20:44, :] = (
        10.0 + 0.2 * ys[20:44, 20:44, None] + 0.1 * xs[20:44, 20:44, None]
    ).astype(np.float32)
    data[28:36, 28:36, :] = -5.0
    network = load_network(weights_dir / CONVERTED_NAME, default_spec())
    labels, chunk_size, chunked = infer_volume(
        data,
        np.eye(4, dtype=np.float64),
        default_spec(),
        network,
        chunk_size=None,
        overlap_percent=90,
    )
    assert (chunk_size, chunked) == (8, True)
    assert labels.shape == data.shape
    assert labels.dtype == np.int16
    assert set(np.unique(labels).tolist()) <= set(default_spec().class_labels)
