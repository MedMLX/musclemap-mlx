"""MedMLX declaration and preflight rejection contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import write_volume

from musclemap_mlx import medmlx


def _image(path: Path) -> None:
    write_volume(path, np.ones((8, 9, 2), dtype=np.float32), np.eye(4), dtype=np.float32)


def test_existing_output_is_rejected_before_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "image.nii.gz"
    _image(image)
    output = tmp_path / "out"
    output.mkdir()
    (output / medmlx.OUTPUT_NAME).write_bytes(b"kept")

    def fail_weights(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("weights were resolved before checking existing outputs")

    monkeypatch.setattr(medmlx, "weights_file", fail_weights)
    with pytest.raises(InvalidInputError, match="overwrite=True"):
        medmlx.run(image_path=image, output_dir=output)


def test_missing_converted_file_is_an_asset_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "image.nii.gz"
    _image(image)

    def fail_mlx() -> None:
        raise AssertionError("MLX was imported before weights were resolved")

    monkeypatch.setattr(medmlx, "import_mlx", fail_mlx)
    with pytest.raises(AssetNotReadyError, match="does not exist"):
        medmlx.run(
            image_path=image,
            weights_path=tmp_path / "weights",
            output_dir=tmp_path / "out",
        )


def test_invalid_precision_is_rejected(tmp_path: Path) -> None:
    image = tmp_path / "image.nii.gz"
    _image(image)
    with pytest.raises(InvalidInputError, match="precision"):
        medmlx.run(
            image_path=image,
            output_dir=tmp_path / "out",
            precision=cast(Literal["source-fp32", "fast-fp16"], "fp8"),
        )


@pytest.mark.metal
@pytest.mark.oracle
def test_loaded_model_matches_one_shot_runs(
    mx: MlxRuntime, weights_dir: Path, reference_dir: Path, tmp_path: Path
) -> None:
    """A loaded network reproduces one-shot masks for two different inputs, then rejects reuse."""
    images = (reference_dir / "small_input.nii.gz", reference_dir / "window_input.nii.gz")
    with medmlx.load_model(weights_path=weights_dir, precision="source-fp32") as model:
        loaded = [
            model.run(image_path=image, output_dir=tmp_path / f"loaded{index}")
            for index, image in enumerate(images)
        ]
    with pytest.raises(RuntimeError):
        model.run(image_path=images[0], output_dir=tmp_path / "closed")
    for index, (image, result) in enumerate(zip(images, loaded, strict=True)):
        single = medmlx.run(
            image_path=image,
            weights_path=weights_dir,
            output_dir=tmp_path / f"single{index}",
            precision="source-fp32",
        )
        loaded_mask = Path(cast(dict[str, str], result["outputs"])["mask"])
        single_mask = Path(cast(dict[str, str], single["outputs"])["mask"])
        assert loaded_mask.read_bytes() == single_mask.read_bytes()
