"""Native Metal execution against recorded MONAI outputs."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest
from medmlx_core.outputs import validate_outputs
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_monai_volume, read_volume

from musclemap_mlx import medmlx
from musclemap_mlx.config import CONVERTED_NAME, default_spec
from musclemap_mlx.pipeline import infer_volume
from musclemap_mlx.weights import load_network

pytestmark = [pytest.mark.metal, pytest.mark.oracle]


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
