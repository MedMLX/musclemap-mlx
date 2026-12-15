"""Console-script contract for the download and segment subcommands."""

from __future__ import annotations

from pathlib import Path

import pytest

from musclemap_mlx.cli import main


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


def test_download_exports_pinned_cache_via_medmlx_core_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "model.safetensors").write_bytes(b"weights")
    pinned = "52bb2c3c4c5c0a9eb1e130cfa36b51d103ef0ab4"
    (cache / ".medmlx-revision").write_text(pinned + "\n", encoding="utf-8")
    dest = tmp_path / "exported"

    def _fake_dir(_model_id: str) -> Path:
        return cache

    def _fake_rev(_model_id: str) -> str:
        return pinned

    monkeypatch.setattr("musclemap_mlx.cli.weights_dir", _fake_dir)
    monkeypatch.setattr("musclemap_mlx.cli.pinned_revision", _fake_rev)
    code = main(["download", "--model-dir", str(dest)])
    assert code == 0
    assert (dest / "model.safetensors").read_bytes() == b"weights"
    assert (dest / ".medmlx-revision").read_text(encoding="utf-8").strip() == pinned
    assert "exported" in capsys.readouterr().out


def test_download_rejects_custom_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["download", "--repo", "other/repo", "--model-dir", str(tmp_path)])
    assert code == 1
    assert "AssetNotReadyError" in capsys.readouterr().err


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
