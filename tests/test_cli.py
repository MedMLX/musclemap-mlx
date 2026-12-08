"""Console-script contract for the download and segment subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from medmlx_core.volumes import write_volume

from musclemap_mlx.cli import main


def _image(path: Path) -> None:
    write_volume(path, np.ones((8, 9, 2), dtype=np.float32), np.eye(4), dtype=np.float32)


def test_help_and_version_exit_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    assert "segment" in capsys.readouterr().out
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert capsys.readouterr().out.strip()


def test_missing_segment_arguments_exit_two() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["segment"])
    assert caught.value.code == 2


@pytest.mark.parametrize("revision", ["abc", "0" * 39])
def test_download_rejects_invalid_revision_before_network(
    tmp_path: Path, revision: str
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["download", "--revision", revision, "--model-dir", str(tmp_path)])
    assert caught.value.code == 2


def test_segment_missing_input_reports_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "segment",
            "--image-path",
            str(tmp_path / "missing.nii.gz"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "InvalidInputError" in captured.err


def test_segment_result_is_json_when_stubbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    image = tmp_path / "image.nii.gz"
    _image(image)

    def fake_run(*, image_path: Path, output_dir: Path) -> dict[str, object]:
        """Stub."""
        del image_path, output_dir
        return {"outputs": {"mask": "/tmp/mask.nii.gz"}, "details": {"requires_human_review": True}}

    monkeypatch.setattr("musclemap_mlx.medmlx.run", fake_run)
    code = main(
        [
            "segment",
            "--image-path",
            str(image),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["details"]["requires_human_review"] is True
