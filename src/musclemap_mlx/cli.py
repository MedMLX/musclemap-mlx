"""Command line for MuscleMap v1.4: optional weights download, then segmentation.

Every subcommand prints one JSON object on stdout. Errors print one line on stderr
and exit 1; usage errors exit 2. The ``segment`` options are generated from the
``run`` signature and its docstring.
"""

from __future__ import annotations

import argparse
import re
import shutil
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

from medmlx_core.cli import add_options, call, execute
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.files import write_atomic
from medmlx_core.weights import pinned_revision, weights_dir, weights_repo, weights_revision

from musclemap_mlx.config import MODEL_ID

_COMMIT = re.compile(r"[0-9a-f]{40}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return its exit status."""
    from musclemap_mlx.medmlx import run

    default_repo = weights_repo(MODEL_ID) or "MedMLX/musclemap-mlx"
    parser = argparse.ArgumentParser(
        prog="musclemap-mlx",
        description="MuscleMap v1.4 whole-body segmentation with native MLX",
    )
    parser.add_argument("--version", action="version", version=version("musclemap-mlx"))
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download converted weights from the Hub")
    download.add_argument(
        "--repo",
        default=default_repo,
        help="Hugging Face repository (default: %(default)s)",
    )
    download.add_argument(
        "--revision", type=_commit, help="Override the reviewed 40-character commit"
    )
    download.add_argument(
        "--model-dir", type=Path, help="Destination folder; omit to use the cache"
    )

    segment = commands.add_parser("segment", help="Segment one 3D NIfTI volume")
    add_options(segment, run)

    args = parser.parse_args(argv)
    if args.command == "download":
        return execute(
            parser.prog, lambda: _download(args.repo, args.revision, args.model_dir, default_repo)
        )
    return execute(parser.prog, lambda: call(run, args))


def _commit(value: str) -> str:
    if not _COMMIT.fullmatch(value):
        raise argparse.ArgumentTypeError("must be a full 40-character lowercase commit hash")
    return value


def _download(
    repo: str, revision: str | None, model_dir: Path | None, default_repo: str
) -> dict[str, object]:
    """Download the pinned MedMLX bundle via ``medmlx_core.weights``."""
    if repo != default_repo:
        raise AssetNotReadyError(
            f"Custom weight repositories are unsupported; expected {default_repo}, got {repo}",
            hint="Download custom weights locally and pass --weights-path to segment.",
        )
    pinned = pinned_revision(MODEL_ID)
    if revision is not None and revision != pinned:
        raise AssetNotReadyError(
            f"Unsupported revision {revision}; MuscleMap pins {pinned}",
            hint="Omit --revision to use the pinned MedMLX bundle, or pass --weights-path.",
        )
    cached = weights_dir(MODEL_ID)
    resolved = weights_revision(cached) or pinned
    if resolved is None:
        raise AssetNotReadyError("The completed MuscleMap cache has no revision")
    folder = cached if model_dir is None else model_dir.expanduser().absolute()
    if folder != cached:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".medmlx-revision").unlink(missing_ok=True)
        for source in cached.iterdir():
            if source.is_file() and not source.name.startswith("."):
                shutil.copyfile(source, folder / source.name)
        write_atomic(
            folder / ".medmlx-revision",
            lambda staged: staged.write_text(resolved + "\n", encoding="utf-8"),
            prefix=".revision-",
        )
    return {"model_dir": folder.as_posix(), "repo": repo, "revision": resolved}


if __name__ == "__main__":
    raise SystemExit(main())
