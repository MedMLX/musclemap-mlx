# musclemap-mlx

Native MLX port of MuscleMap v1.4 contrast-agnostic whole-body segmentation.

## Commands

```sh
make env       # locked Python 3.13 environment
make qa        # Ruff and strict Pyright; needs host Node, runs no models
make test      # offline package and CPU geometry contracts; no weights
make metal     # opt-in native parity
make oracle    # opt-in CPU MONAI 1.3.2 geometry
make fixtures  # synthetic MONAI references via the Python 3.11 oracle environment
make convert   # deterministic safetensors and record
make build     # sdist and wheel
```

In `source-fp32`, final masks matched the pinned MuscleMap reference on one
compact CT and one compact MRI. The default `fast-fp16` differs in under 0.1% of
foreground voxels (inputs and tolerances in `docs/technical.md`).

## Rules

- Open pull requests against `main`. Releases are tagged `vX.Y.Z` on `main`.
- `README.md` follows the MedMLX runtime layout (match `segresnet-mlx`) and is
  the only user doc. Developer verification goes in `docs/development.md`. This
  file, `Makefile`, `docs/development.md`, `environment/` and `reference/` stay
  out of the published package.
- Keep 114 output channels, the original 113 anatomical label IDs, instance
  normalization (no affine), LeakyReLU 0.01 and residual semantics.
- Preserve RAS orientation, `pix_dim [1, 1, -1]` (source slice spacing),
  nonzero normalization, crop margin 20, end padding to `[256, 256, 1]`,
  bilinear inverse geometry, argmax order and label remap.
- Network inference, sliding-window extraction, Gaussian blending and
  axis-aligned bilinear argmax run in native MLX on Metal. CPU work is limited
  to NIfTI IO, preprocessing, oblique inverse geometry and the largest-component
  filter. No PyTorch or CPU network fallback.
- Keep interfaces typed (no `typing.Any` or type-ignore comments).
- Tests never import `scripts/` (run it by path).
- Keep fixtures, converted weights, synthetic images and run artifacts under
  ignored `build/`.

## Upstream code, weights and data

- Keep `reference/` read-only and preserve upstream licensing and weight terms.
- Upstream code: `MuscleMap/MuscleMap` at
  `35a2138a4a3a63be713bae5584632ffc6433b960` (MIT).
- Assets: Zenodo record 21929873 (contrast-agnostic wholebody v1.4). The
  converter checks expected sizes before `torch.load(..., weights_only=True)`.
  Never bypass checkpoint safety or invent trained parameters.
