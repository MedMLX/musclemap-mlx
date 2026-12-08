"""Check publisher asset completeness without deserializing checkpoint data."""

from __future__ import annotations

from pathlib import Path

ASSETS = {
    "contrast_agnostic_wholebody_model.pth": 104884148,
    "contrast_agnostic_wholebody_model.json": 10555,
    "LICENSE": 1087,
}


def verify_assets(folder: Path) -> dict[str, str]:
    """Check publisher file sizes and return each asset's absolute path.

    Raises:
        ValueError: An asset is missing or incomplete for Zenodo record 21929873.
    """
    paths: dict[str, str] = {}
    for name, size in ASSETS.items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Missing asset: {path}; obtain it from Zenodo record 21929873")
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected size for {name}; expected {size} bytes")
        paths[name] = path.absolute().as_posix()
    return paths
