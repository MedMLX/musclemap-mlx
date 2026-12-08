# MuscleMap-MLX Invariants and Formal Proofs

This document summarizes the formal SMT-LIB 2 (`z3`) proofs in `tests/proofs/` and
the property-based checks in `tests/test_properties.py`.

## Z3 SMT2 Proofs (`tests/proofs/`)

Run with `pytest tests/proofs/test_proofs.py` (requires `z3` on `PATH` via `shutil.which("z3")`).
Every proof encodes the negation of its safety/correctness obligation so an `unsat` verdict
establishes universal validity across all admissible dimensions.

- **`col2im.smt2`** (`nhwc_col2im_s2_vec4` in `src/musclemap_mlx/network.py`):
  - Every parity branch `(oy & 1, ox & 1)` accesses strictly in-bounds input coordinates
    `(sy, sx, k)` with `k = 3 * ky + kx in [0, 9)` matching `2 * sy + ky - 1 == oy` and
    `2 * sx + kx - 1 == ox`.
  - Completeness: every valid input cell `(sy, sx, ky, kx)` contributing to `(oy, ox)` is
    accumulated by the active parity branch with zero missed or duplicate taps.
  - Mixed-radix flat-indexing bounds and injectivity hold inductively across `(N, H_in, W_in, 9, C4)`.

- **`instnorm.smt2`** (`nhwc_instnorm_leaky_bias(_res)_vec4` in `src/musclemap_mlx/network.py`):
  - Shared-memory reduction `sh[32][16]` stays strictly in bounds across tree strides
    `{16, 8, 4, 2, 1}` for `tg_x in {8, 16}`, and `grid_x` covers all `c4 in [0, C4)`.
  - Every spatial element `hw in [0, HW)` is visited by a unique lane `ty = hw mod 32`.
  - Shift-centering `(x + b) - (x_0 + b)` cancels constant DC offsets and channel biases
    identically before variance accumulation, and `variance + eps > 0` holds for `eps > 0`.

- **`bilinear_argmax.smt2`** (`nhwc_bilinear_argmax_vec4` and `axis_aligned_inverse_2d`):
  - The vectorized loop `c4 in [0, C4_valid), k in [0, 4)` with `c = 4 * c4 + k < 114` visits
    every output class `0..113` in ascending order (preserving first-maximum tie breaking) with
    `c4 < C4`.
  - Every `acc4` and `counts` access is guarded by `vx* && vy*` within `[0, ch) x [0, cw)`.
  - Bilinear corner weights are nonnegative, collapse to `0` when an entire axis falls outside
    the crop (returning `class_labels[0]`), and Z-crop offsets map `slice_idx in [0, crop_d)`
    injectively into `[crop_start_d, crop_start_d + crop_d) subset [0, OD)`.

- **`components.smt2`** (`keep_largest_components` in `src/musclemap_mlx/geometry.py`):
  - Two's-complement `int16 <-> uint16` indexing (`L >= 0 ? L : L + 65536`) is a bijection
    between nonzero `int16` IDs `[-32768, 32767] \ {0}` and `find_objects` slots `[1, 65535]`.
  - Mixed-radix and translation invariance guarantees full-volume row-major raster order is
    identical to bounding-box raster order, preserving component numbering and tie breaking.

## Hypothesis Property Invariants (`tests/test_properties.py`)

- **Header rectification**: `read_monai_volume` replaces an `sform` whose spacing disagrees
  with `pixdim` using the stored `qform` even when `qform_code == 0`.
- **Symlink-safe output**: `output_targets` + `publish` + `write_mask` never overwrites a
  symlink target and writes a regular `int16` NIfTI volume.
- **Component filtering**: `keep_largest_components` matches full-volume 6-connected filtering
  (including raster tie breaking, negative `int16` IDs, `inplace=True`, and idempotence).
- **Bug fixes & optimizations**:
  - `MuscleMapUNet` rejects `out_channels` outside `[1, 128]` before computing `pad_extra`.
  - `_slice_windows` uses `dense_patch_slices`, never emits negative starts, and covers the image.
  - `read_chunk` reproduces NiBabel integer quantization/rescaling in memory bit-for-bit.
  - `axis_aligned_inverse_2d` keeps Z-cropped axis-aligned volumes on the 2D Metal path.
