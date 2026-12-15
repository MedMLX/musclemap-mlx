"""MuscleMap v1.4 whole-body segmentation with native MLX on Apple Silicon."""

from __future__ import annotations

from importlib.metadata import version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from musclemap_mlx.medmlx import load_model as load_model
    from musclemap_mlx.medmlx import run as run

__all__ = ["load_model", "run"]


def __getattr__(name: str) -> object:
    """Resolve ``__version__`` and the runner names on first access, without importing MLX."""
    if name == "__version__":
        return version("musclemap-mlx")
    if name == "load_model":
        from musclemap_mlx.medmlx import load_model

        return load_model
    if name == "run":
        from musclemap_mlx.medmlx import run

        return run
    raise AttributeError(name)
