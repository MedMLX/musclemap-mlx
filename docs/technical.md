# MuscleMap v1.4 implementation and qualification

The MLX runtime matches the pinned MuscleMap reference on two compact examples
(CT and MRI): final masks are identical in `source-fp32`, and the default
`fast-fp16` differs in under 0.1% of foreground voxels. This page is for
maintainers who need the reference contract, the acceptance criteria, the
measurements and the commands to reproduce them.

## Reference contract

- **Source:** [MuscleMap/MuscleMap at
  35a2138](https://github.com/MuscleMap/MuscleMap/tree/35a2138a4a3a63be713bae5584632ffc6433b960),
  with the contrast-agnostic wholebody v1.4 checkpoint and JSON configuration
  from [Zenodo record 21929873](https://zenodo.org/records/21929873). Both
  source and publisher assets carry the MIT grant. Attribution and the complete
  license travel with the converted bundle.
- **Conversion:** `torch.load(weights_only=True)` and the standard safetensors
  writer, followed by exact tensor comparisons.
- **Network:** MONAI's 2D residual UNet with one input, 114 outputs, channels
  (64, 128, 256, 512, 1024), strides (2, 2, 2, 2), two residual units, instance
  normalization (epsilon 1e-5, no affine parameters), LeakyReLU slope 0.01, and
  the upstream residual and transposed-convolution ordering. All 46 float32
  checkpoint tensors keep their original names and values.
- **Labels:** the runtime checks the complete publisher label table: all 113 IDs,
  names, sides, regions and channel order must match. Background is channel and
  ID 0. Anatomical IDs are not renumbered in the saved mask.
- **Preprocessing** (follows `mm_segment.py`): apply NIfTI scaling, orient to
  RAS, resample to `[1, 1, -1]` mm (retain source slice spacing), normalize
  nonzero voxels, crop positive foreground with margin 20, then pad at the end
  to at least 256x256x1.
- **Inference:** the slice inferer uses 256x256 windows, batch size 1, Gaussian
  sigma scale 0.125 and 90% overlap. Inverse pad and crop, bilinear spacing
  restoration and orientation run on logits before argmax and anatomical
  remapping. The largest 6-connected components are selected after assembling
  all chunks.
- **Chunking:** split along the inferior-to-superior axis, even when it is
  stored first or second. Leave blank chunks as background and reject a scan
  with no foreground in any chunk. As in `mm_util.run_inference`, preprocess
  each chunk independently. NiBabel rescales float32 data stored with an integer
  header, which can change zeros and therefore nonzero normalization. The native
  runtime reproduces that round trip in memory. Skipping
  it initially caused 228 CT and 190 MRI final-voxel differences in these
  examples. The default is eight axial slices. A chunk size at least the depth
  skips chunk serialization and processes the whole image. Comparisons require
  the same chunk size.
- **Where it runs:** MLX on Metal handles resampling, network inference,
  sliding-window extraction, Gaussian blending and bilinear argmax. When the
  inverse transform moves voxels across axes by less than 0.001 voxel and
  preserves slice depth, the runtime reduces logits one slice at a time.
  Otherwise it stages the chunk's 114 channels on the host for 3D resampling.
  The host also handles NIfTI I/O, normalization and connected-component
  filtering. An unavailable Metal device fails explicitly.
- **Precision modes:** `source-fp32` keeps float32 weights and activations.
  `fast-fp16` (default) uses float16 network convolutions and
  `matmul`/`col2im` transposed convolutions, with float32 statistics in the
  fused Metal instance normalization and float32 Gaussian accumulation. On a
  slice wider than one window it blends the normalized output of the top
  transposed convolution and applies the final residual unit once per slice, in
  float32.
- **Output:** int16, with the original affine, distinct qform and sform
  matrices and codes, and unit metadata. Unknown spatial units are interpreted
  as mm while retaining the original unit field. Meter and micron headers are
  converted to mm. Other units are rejected.

## Real inputs and acceptance criteria

The complete compact CT and MRI test volumes are from
[TotalSegmentator at d89e47f](https://github.com/wasserth/TotalSegmentator/tree/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files).
Its [official test commands](https://github.com/wasserth/TotalSegmentator/blob/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/tests.sh)
supply the CT input to CT inference and the MRI input to `total_mr`, and
modality comes from that source definition. Their NIfTI affines define 3 mm
voxels. Both have unspecified unit fields, qform code 0 and sform code 2. No
header fields were altered.

| Input | Shape | Orientation | Foreground IDs present |
| --- | --- | --- | --- |
| `example_ct_sm.nii.gz` | 122x101x30 | RAS | 10 |
| `example_mr_sm.nii.gz` | 117x91x20 | LPS | 10 |

Acceptance was fixed before comparison:

- Finite float32 network and restored logits within `atol=5e-4, rtol=1e-5`.
- Exact final anatomical masks after component filtering.
- Equal output shape, affine, spatial forms and codes, and units; int16 storage.

Network comparisons use the same tensor windows. Restored-logit comparisons
include native preprocessing, Gaussian aggregation and inverse geometry. CPU
reduction rounding is reported separately.

## Parity results

| Measurement | CT | MRI |
| --- | --- | --- |
| Maximum network-logit absolute error | 1.47e-4 | 1.36e-4 |
| Maximum restored-logit absolute error | 1.15e-4 | 1.03e-4 |
| Final mismatched voxels | 0 / 369,660 | 0 / 212,940 |
| Dice for every foreground ID present | 1.0 | 1.0 |
| Output grid, forms and units | Preserved | Preserved |

- **Native run:** Python 3.13, MLX 0.32.4, float32, Apple Silicon Mac.
- **Reference:** Python 3.11, PyTorch 2.4.1, MONAI 1.3.2, NumPy 1.24.4,
  NiBabel 5.2.1, SciPy 1.11.4, one CPU thread. It ran on the Mac and on a
  separate Linux host with the same pinned dependencies. The table reports the
  largest error across the two executions. Both examples used eight-slice
  chunks and 90% overlap. The development reference now runs PyTorch 2.14.1 and
  MONAI 1.6.2 with the MONAI 1.3.2 crop and inversion behavior set explicitly.
  It gives the same masks on both examples.
- **Preprocessing:** CT differed by at most 4.77e-7 after float32
  normalization. MRI matched exactly. Reference reader pixels were checked
  independently with pinned NiBabel.
- **Public package runner:** `source-fp32` produced the exact reference masks.
  The default `fast-fp16` with MLX 0.32.5 differed in 17 of 369,660 CT voxels
  and 10 of 212,940 MRI voxels, with lowest per-label Dice of 0.9976 and 0.9984.
- **Scope:** the measurements establish parity on two compact examples. They do
  not measure manual-label accuracy or all 113 anatomical structures.

## Inference performance

On an M5 Max, the optimized runtime runs the compact CT in 6.81 s and the MRI
in 2.48 s warm, 2.4 times faster than the baseline. Two later changes each
shortened the `fast-fp16` run on a full abdominal CT (18.3 → 15.6 s, then
16.0 → 9.9 s, each against its own baseline).

### Measurement setup

- **Machine:** Apple M5 Max, 128 GB, macOS 27.2, Python 3.13.17, MLX 0.32.4,
  SciPy 1.18.1, full float32 products (MLX 0.32.5 where stated).
- **Method:** alternating fresh-process pairs. Timing includes preprocessing,
  chunk serialization, network execution, blending, inverse geometry and
  component filtering. Initial image loading and final mask writing are outside
  the timer. Times are medians. Masks matched voxel for voxel in every case.
- **Parity:** both compact examples still matched the MONAI reference exactly
  after the Winograd change.

### Network compile, batching and prefetch

The optimized runtime compiles the float32 network, exports contiguous
channel-first logits, and blends independent slices as a 2D image batch. The
host commits one batch's slices while Metal runs the next. Inverse resampling
writes directly to float32 output and processes up to eight independent channels
concurrently, and SciPy retains double-precision interpolation arithmetic.
Window batch size, overlap, chunking, normalization and label order are
preserved.

Baseline `d1f5538`; six alternating pairs, each with one cold and one warmed
segmentation of the complete compact images, eight-slice chunks, 90% overlap:

| Input | Warm baseline | Warm optimized | Cold baseline | Cold optimized | Warm speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| CT | 16.43 s | 6.81 s | 16.12 s | 6.82 s | 2.41x |
| MRI | 6.02 s | 2.48 s | 6.22 s | 2.44 s | 2.43x |

- **Ratio intervals:** the paired 97% intervals for the optimized/baseline warm
  time were 0.329–0.480 for CT and 0.373–0.448 for MRI.
- **Process footprint:** peak increases over setup were 1839→1860 MB for CT and
  1764→1784 MB for MRI, within the 2% comparison threshold. These counters
  include host arrays and differ from the MLX allocator counter.
- **Correctness:** both complete masks matched the recorded MONAI reference
  exactly (582,600 voxels total). All seven recorded network windows passed the
  `atol=5e-4, rtol=1e-5` contract with maximum absolute error 1.42e-4. All
  24,980,592 blended logits of a two-slice CT workload were bit-identical.

During chunked runs, one worker thread reads the next chunk and performs its
source-header round trip. Metal preprocessing stays on the calling thread.
Against `7a5169f`, twelve alternating pairs gave warm CT time of 5.79 → 5.50 s
(paired 96% ratio interval 0.914–0.956) and MRI of 2.37 → 2.26 s
(0.938–0.996). Peak process footprint was unchanged, and a window ran in about
6.9 ms. The fused Metal pipeline that followed adopted 128-channel top-layer
alignment, `SW_BATCH_SIZE=16`, vec4 Metal instance normalization, Metal Gaussian
blending and bilinear argmax, and opt-in `fast-fp16`.

### Largest-component filter

The filter labels each anatomical ID inside that ID's bounding box
(`scipy.ndimage.find_objects`) instead of scanning the whole volume once per ID.
Raster order inside a box is the order of the full volume, so component
numbering, the tie between equal-sized components and the returned mask are
unchanged. One host run over a 543x543x128 crop of a 57-label TotalSegmentator
map of the autoPET-III CT took 8.15 s before and 0.23 s after. The masks matched
voxel for voxel after merging the labels into 15 IDs with many components each,
and with negative IDs.

### Winograd convolutions and fused normalization

MLX 0.32.5 runs a stride-1 3x3 convolution through Winograd F(6,3) when
batch x height x width is at least 4,096 and both channel counts are multiples
of 32 with a sum of at least 256. On every call it transforms the filters and
copies the input into a zero-padded buffer. The runtime's own kernels keep that
arithmetic (the transform matrices, the order of the SIMD-group matrix products
and the batched matrix product) for the convolutions MLX would select. They
transform the filters once at load and apply the padding as tiles are read. The
normalized output of the top transposed convolution is no longer stored. One
kernel computes its per-channel statistics, and the final convolution applies
the normalization as it reads its input and again as it adds the residual.
Network logits are bit-identical to the previous path in both precision modes
(276,430,848 values from 37 windows).

Fresh-process pairs with default settings, MLX 0.32.5, against `642f6c5`:

| Input | Precision | `642f6c5` | `a1708de` |
| --- | --- | ---: | ---: |
| 16 middle slices of a 543x543x567 whole-body CT | `source-fp32` | 34.9 s | 30.5 s |
| 16 middle slices of a 543x543x567 whole-body CT | `fast-fp16` | 22.3 s | 18.0 s |
| 512x512x99 abdominal CT | `source-fp32` | 32.1 s | 28.1 s |
| 512x512x99 abdominal CT | `fast-fp16` | 18.3 s | 15.6 s |

Six alternating pairs over a 16-slice crop of the abdominal CT (1,296 windows)
gave a warm-time ratio of 0.84-0.86 in `source-fp32` and 0.83-0.86 in
`fast-fp16` (97% intervals) against the same code with MLX's Winograd path and
the stored normalization.

### Further `fast-fp16` changes

`source-fp32` kept its arithmetic and its masks. `fast-fp16` changed in four
places:

- The final residual unit is linear in its input, so the windows of a slice
  blend the normalized output of the top transposed convolution and the unit
  runs once per slice, in float32 and in bands of rows.
- The two 64-channel 3x3 convolutions run through Winograd with a fifth of the
  multiplications.
- Instance normalization reads each tensor once for its statistics, taking the
  sum and the sum of squares about the mean of 32 values spread over the image.
- On the M5 neural accelerators, `mx.matmul` multiplies float16 about 2.5 times
  faster than `mx.conv2d`, so each resolution-changing unit gathers its 3x3
  stride-2 patches once and multiplies them by both of its filters.

Five alternating fresh-process pairs against `a1708de`, medians in `fast-fp16`:

| Input | Windows | `a1708de` | Current |
| --- | ---: | ---: | ---: |
| 16 middle slices of a 543x543x567 whole-body CT | 9,216 | 20.0 s | 12.2 s |
| 512x512x99 abdominal CT | 8,019 | 16.0 s | 9.9 s |

- **Memory:** peak MLX memory fell from 2.7 to 2.4 GB on the crop and from 2.4
  to 2.2 GB on the abdominal CT.
- **Mask difference** against `source-fp32`:

  | Input | Differing foreground voxels | Lowest per-label Dice |
  | --- | --- | ---: |
  | Abdominal CT | 0.04% (365 of 948,812; 611 at `a1708de`) | 0.9990 |
  | Crop | 0.10% (23 of 24,058) | 0.9986 |

- **Warm-time ratio** over six alternating pairs on the 16-slice abdominal crop:
  0.54-0.63 in `fast-fp16` and 0.98-1.03 in `source-fp32` (97% intervals).

## Peak memory

Peak MLX memory with default settings (eight-slice chunks, 90% overlap) is 2.4 GB
for `fast-fp16` and 4.4 GB for `source-fp32`. These are the README values:
`details.peak_memory_bytes` (`mx.get_peak_memory()` after `mx.reset_peak_memory()`)
on the 16 middle slices of the 543x543x567 autoPET-III whole-body CT resampled
to 1.5 mm, MLX 0.32.5, Apple M5 Max.

- **Crop equals whole volume:** each eight-slice chunk runs on its own, so the
  crop's peak is the whole volume's. At 75% overlap, the crop and the full 567
  slices both peaked at 4.8 GB.
- **Where the memory goes:** the network's full-resolution output layer holds
  nearly all of a call's memory. The network compiles as two stages, split after
  the top transposed convolution, and the first is evaluated before the second
  is built. Each window batch also finishes before the next network call starts,
  while the previous batch is committed on the host. Built as one graph with
  overlapping batches, the `source-fp32` run peaked at 7.0 GB with the same
  mask. `fast-fp16` runs that layer once per slice, after the slice's window
  batches are released.
- **Between runs:** a run frees its weights when it returns, so consecutive runs
  in one process do not add to each other's peak.

## Reproduce

Install the published runtime and download the public qualification tools at their
reviewed revision. The reference uses Python 3.11; native execution uses Python
3.13 on Apple Silicon. The source distribution supplies the configuration parser
for the reference environment, without installing an MLX runtime there.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install musclemap-mlx==0.2.0
hf download MedMLX/musclemap-mlx --revision 05fa11f1f13ded18d2efdb7a8e1dab77bd600234 --include 'qualification/*' --local-dir validation

# Obtain the same published source used by the installed runtime.
python - <<'PYCODE'
import json, urllib.request
metadata = json.load(urllib.request.urlopen("https://pypi.org/pypi/musclemap-mlx/0.2.0/json"))
url = next(item["url"] for item in metadata["urls"] if item["packagetype"] == "sdist")
urllib.request.urlretrieve(url, "musclemap_mlx-0.2.0.tar.gz")
PYCODE
tar -xf musclemap_mlx-0.2.0.tar.gz
uv venv --python 3.11 oracle-env
uv pip install --python oracle-env/bin/python -r validation/qualification/requirements.txt
mkdir -p weights results
curl -L https://zenodo.org/records/21929873/files/contrast_agnostic_wholebody_model.pth -o weights/contrast_agnostic_wholebody_model.pth
curl -L https://zenodo.org/records/21929873/files/contrast_agnostic_wholebody_model.json -o weights/contrast_agnostic_wholebody_model.json
curl -L https://zenodo.org/records/21929873/files/LICENSE -o weights/LICENSE
curl -L https://raw.githubusercontent.com/wasserth/TotalSegmentator/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_ct_sm.nii.gz -o ct.nii.gz
curl -L https://raw.githubusercontent.com/wasserth/TotalSegmentator/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_mr_sm.nii.gz -o mr.nii.gz

PYTHONPATH=musclemap_mlx-0.2.0/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  oracle-env/bin/python validation/qualification/make_reference_fixtures.py \
  --assets weights --image ct.nii.gz --output results/ct-reference
musclemap-mlx download --model-dir converted
python validation/qualification/qualify_real.py \
  --reference results/ct-reference --weights converted --output results/ct-parity.json
```

Repeat the last reference and comparison commands with `mr.nii.gz` and separate
MRI result paths. The recorder can run on Linux; copy its result folder to the
Mac for native comparison. `qualify_real.py` exits unsuccessfully for logit
failures or any final mask mismatch and records per-chunk errors and per-label
Dice. Generated images, weights, reference arrays and run output stay outside Git.
