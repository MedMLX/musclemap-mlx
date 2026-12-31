<div align="center">

# MuscleMap

Segment 113 muscles and bones in whole-body MRI or CT scans with MuscleMap v1.4.

[![PyPI](https://img.shields.io/pypi/v/musclemap-mlx)](https://pypi.org/project/musclemap-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/musclemap-mlx)](https://pypi.org/project/musclemap-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/musclemap-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-MIT-blue)](https://github.com/MedMLX/musclemap-mlx/blob/v0.5.2/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/musclemap-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/musclemap-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/musclemap-mlx/main/docs/example.png" alt="Posterior 3D surface render of MuscleMap muscle and bone labels from neck to thigh, beside an axial CT slice through both hips with the hip and thigh muscles, pelvis and femora labeled" width="100%"></a>

<sub>Whole-body CT from [autoPET-III-Lite](https://huggingface.co/datasets/YongchengYAO/autoPET-III-Lite) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)), resampled to 1.5 mm and segmented with default settings. Surfaces and contours are smoothed for display.</sub>

[Model guide](https://medmlx.org/models/musclemap-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/musclemap-mlx) · [Original model](https://github.com/MuscleMap/MuscleMap)

</div>

| Input | Output |
| :--- | :--- |
| 3D MRI or CT · NIfTI | 113-label muscle and bone mask on the input grid |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `musclemap` | 105 MB | 2.4 GB | 543×543×567 whole-body CT, 1.5 mm |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "musclemap-mlx>=0.5.2"
```

## Run

```python
from musclemap_mlx import run

result = run(image_path="mri.nii.gz", output_dir="out")
print(result["outputs"]["mask"])
```

Weights download from [`MedMLX/musclemap-mlx`](https://huggingface.co/MedMLX/musclemap-mlx)
on first use; `musclemap-mlx download` or `medmlx setup musclemap` downloads ahead of
time. For local weights, pass `weights_path` as a folder containing `model.safetensors`.

To segment several volumes with one loaded network, use `load_model`. It takes
`weights_path` and `precision`; each `model.run` call takes the other arguments of `run`:

```python
from musclemap_mlx import load_model

with load_model() as model:
    for case in ["case1", "case2"]:
        model.run(image_path=f"{case}.nii.gz", output_dir=f"out/{case}")
```

To try it on a small public MRI from TotalSegmentator's test data:

```bash
curl -L https://raw.githubusercontent.com/wasserth/TotalSegmentator/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_mr_sm.nii.gz -o mri.nii.gz
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One finite 3D MRI or CT in `.nii` or `.nii.gz`; the model is contrast-agnostic |
| `output_dir` | Directory for `mask.nii.gz`; created if missing |
| `weights_path` | Optional folder containing `model.safetensors` |
| `chunk_size` | Axial slices per pass, regardless of storage order. The default `None` uses 8. Set a positive integer at least as large as the axial slice count for one pass. |
| `overlap_percent` | Gaussian slice-window overlap, 0–99; default 90, as upstream |
| `precision` | `fast-fp16` (default) or `source-fp32` |
| `overwrite` | `False` by default; an existing mask is replaced only when `True` |

| `precision` | Arithmetic |
| :--- | :--- |
| `fast-fp16` (default) | Float16 network inference with float32 normalization and Gaussian blending |
| `source-fp32` | Float32 network and normalization reproducing the upstream reference masks; peak 4.4 GB |

- **Units:** millimeters or unspecified (read as millimeters, as upstream); meter and
  micron headers are converted to millimeters. 4D images are rejected.
- **Mask:** int16 with background 0 and the original 113 anatomical IDs (not channel
  indices), on the input grid with its affine, qform, sform and units. The largest
  6-connected component of each label is kept.
- **Chunking:** each chunk is normalized independently, as upstream, so changing
  `chunk_size` can change the mask.
- **Return value:** `{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}`;
  the `mask` artifact lists every label ID and name and the input grid it is on, and `details`
  holds voxel counts, chunking and peak MLX memory.
- **Errors:** invalid inputs raise `InvalidInputError`; missing or mismatched weights
  raise `AssetNotReadyError`; inference failures raise `ModelExecutionError`.

### Labels

IDs encode region, structure and side: the last digit is 1 for left and 2 for right,
except the sacrum (6160).

| Region | IDs | Structures |
| :--- | :--- | :--- |
| Neck | 1101–1162 | Levator scapulae, semispinalis cervicis and multifidus, semispinalis capitis, splenius capitis, sternocleidomastoid, longus colli, trapezius |
| Shoulder | 2101–2142 | Supraspinatus, subscapularis, infraspinatus, deltoid |
| Thorax | 4101–4102 | Rhomboid |
| Abdomen | 5101–5142 | Thoracolumbar multifidus, erector spinae, psoas major, quadratus lumborum, latissimus dorsi |
| Pelvis | 6101–6222 | Gluteus minimus, medius and maximus, tensor fasciae latae, iliacus, piriformis, pectineus, obturator internus and externus, gemelli and quadratus femoris; ilium, sacrum, femur |
| Thigh | 7101–7232 | Vastus lateralis, intermedius and medialis, rectus femoris, sartorius, gracilis, semimembranosus, semitendinosus, biceps femoris long and short heads, adductor magnus, longus and brevis; patella |
| Leg | 8101–8222 | Tibialis anterior and posterior, peroneus longus, soleus, medial and lateral gastrocnemius, flexor hallucis longus, extensor digitorum and hallucis longus, flexor digitorum longus, popliteus, plantaris; tibia, fibula |

### Command line

```bash
musclemap-mlx segment --image-path mri.nii.gz --output-dir out
```

`segment` takes the arguments above as flags (`--image-path`, `--output-dir`,
`--weights-path`, `--chunk-size`, `--overlap-percent`, `--precision`, `--overwrite` or `--no-overwrite`)
and prints the result as JSON.
`musclemap-mlx download --model-dir musclemap-weights` exports a local copy of the weights.

### Limits

Accuracy against manual segmentations was not measured. The
[technical notes](https://github.com/MedMLX/musclemap-mlx/blob/main/docs/technical.md)
compare this port with the pinned MuscleMap v1.4 reference on CT and MRI.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `musclemap` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor musclemap
medmlx describe musclemap
```

Open `outputs/cli-muscle/mask.nii.gz` over the source MRI to inspect the muscle and bone labels.

```sh
medmlx run musclemap image_path=mri.nii.gz output_dir=outputs/cli-muscle
```

## License

[MIT](https://github.com/MedMLX/musclemap-mlx/blob/v0.5.2/LICENSE). See [upstream license](https://github.com/MedMLX/musclemap-mlx/blob/v0.5.2/UPSTREAM_LICENSE) and [third-party notices](https://github.com/MedMLX/musclemap-mlx/blob/v0.5.2/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms ([Zenodo record 21929873](https://zenodo.org/records/21929873), MIT).
