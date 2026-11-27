<div align="center">

# CADENCE

**Temporally Coherent Whole-Body Human Mesh Recovery that Preserves Expressive Hand Motion**

Keniel Peart · Jagmohan Chauhan · Indu P. Bodala · Shelly Vishwakarma

University of Southampton

[Project page](https://keniel123.github.io/cadence) · [Paper (arXiv)](https://arxiv.org/abs/2611.26783) · [Weights](https://huggingface.co/keniel123/cadence)

<img src="docs/assets/teaser.jpg" width="420" alt="CADENCE reconstruction of a signer">

</div>

CADENCE recovers whole-body SMPL-X (body, hands and face) from monocular video.
Smoothing a per-frame whole-body estimate removes jitter, but a filter strong
enough to steady the torso also flattens the fast finger strokes that carry
meaning in sign language. CADENCE smooths every joint at its own learned rate,
so the body is stabilised while hand motion survives.

The system has three stages, each usable on its own:

| Stage | What it does | Paper |
|---|---|---|
| **Per-frame estimator** | C-RADIOv4 backbone + 6-layer structured decoder with keypoint-token feedback and wrist-ROI attention → SMPL-X per frame | Sec. 3.1 |
| **Hand pathway** | Re-encodes each hand crop with the same backbone (hand-only LoRA), samples features at 21 hand keypoints and regresses finger pose | Sec. 3.2 |
| **Temporal refiner** | Kinematic-tree attention over the SMPL-X rotation sequence picks, for every joint and frame, a mix of learned zero-phase filters (multi-rate): hands keep fast strokes, the body is smoothed | Sec. 3.3 |

<p align="center"><img src="docs/assets/architecture.png" width="900" alt="CADENCE architecture"></p>

## Installation

Tested with Python 3.11, PyTorch 2.11 and CUDA 12.8 on Windows and Linux. A CUDA GPU
is needed for practical speed (inference runs in bf16 and uses under 4 GB of GPU memory).

```bash
git clone https://github.com/keniel123/cadence.git
cd cadence
conda create -n cadence python=3.11 -y && conda activate cadence
# install PyTorch for your CUDA version first, see https://pytorch.org
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# requirements.txt includes ViTPose+ (onepose, https://github.com/developer0hye/onepose), used for the paper's hand keypoints
```

### Model files

```bash
python scripts/download_weights.py      # CADENCE weights (+ MediaPipe hand model) -> weights/
```

The C-RADIOv4-SO400M backbone ([NVIDIA RADIO](https://github.com/NVlabs/RADIO)) and the
YOLO11 person detector are downloaded automatically on first run. CADENCE's
final-stage backbone adaptation is stored as rank-32 factors in
`cadence_per_frame.pt` and merged into the public RADIO weights at load time.

**SMPL-X** must be downloaded from <https://smpl-x.is.tue.mpg.de> (free registration)
and placed as:

```
body_models/
└── smplx/
    ├── SMPLX_NEUTRAL.npz
    ├── MANO_SMPLX_vertex_ids.pkl      # evaluation only (hand vertices)
    └── SMPL-X__FLAME_vertex_ids.npy   # evaluation only (face vertices)
```

## Quick start

**Video** (tracks the largest person in each frame):

```bash
python demo/run_video.py --input clip.mp4 --output out/
```

writes `out/clip_cadence.mp4` (input next to the mesh overlay) and `out/clip_smplx.npz`.
Use `--no-hands` or `--no-temporal` to switch stages off, and
`--hand-keypoints mediapipe` if hands are small in the frame.

**Images** (every detected person):

```bash
python demo/run_images.py --input photos/ --output out/
```

**Python API:**

```python
import cv2
import numpy as np
from cadence import CadencePipeline

pipe = CadencePipeline.from_pretrained("weights", smplx_dir="body_models")
rgb = cv2.cvtColor(cv2.imread("frame.jpg"), cv2.COLOR_BGR2RGB)
z = pipe.estimate_frame(rgb, person_box)        # (341,) per-frame + hand pathway
z_clip = np.stack(per_frame_estimates)          # (T, 341): estimate_frame output for each frame of a clip
z_seq = pipe.refine_sequence(z_clip)            # (T, 341) temporal refiner
verts, joints = pipe.mesh(z_seq)                # pelvis-relative, metres
```

### Output format

Each frame is a 341-d vector; rotations use the continuous 6-D representation
(first two columns of the rotation matrix, row-major).

| Slice | Content |
|---|---|
| `0:126` | body pose, 21 joints × 6 |
| `126:216` / `216:306` | left / right hand pose, 15 joints × 6 |
| `306:312` | jaw |
| `312:322` | expression (10) |
| `322:328` | global orientation |
| `328:338` | shape β (10) |
| `338:341` | weak-perspective camera `(tx, ty, s)` in crop coordinates |

`cadence.crops.project_to_image` maps the root-relative mesh into image pixels.

## Evaluation

| Benchmark | Command | Metrics |
|---|---|---|
| EHF | `python eval/eval_ehf.py --data <EHF>` | P-MVE all/hand/face, P-MPJPE body/hand |
| 3DPW | `python eval/eval_3dpw.py --root <3DPW> [--temporal]` | PA-MPJPE, MPJPE, Accel |
| EMDB | `python eval/eval_emdb.py --data <val npz> --images <images>` | PA-MPVPE, MPVPE, PA-MPJPE |
| UBody | `python eval/eval_ubody.py --root <UBody> --scenes SignLanguage` | body PA-MPJPE, all/hand PA-PVE |

Each script documents the expected dataset layout at the top.

**Numerical notes.** Inference uses bf16 autocast. The released weights reproduce
the research checkpoint's backbone to within 2.4e-7 per weight; under bf16 this
gives per-frame joint differences of about 0.4 mm on average (2 mm at most) from
the original research code, which is otherwise reproduced exactly (the hand pathway
to 0.02 mm, the temporal refiner bit for bit). The scene
context encoder used during training is not part of the inference model, as in
all reported results.

## Repository layout

```
cadence/                  installable package
  pipeline.py             CadencePipeline: loading + all three stages
  models/per_frame.py     per-frame estimator (backbone features + decoder)
  models/hand_pathway.py  high-resolution hand pathway
  models/temporal_refiner.py  kinematic-aware, content-adaptive multi-rate temporal refiner
  models/radio.py         C-RADIOv4 backbone loader
  keypoints.py            ViTPose+ / MediaPipe hand keypoints
  crops.py geometry.py smplx_utils.py render.py constants.py
demo/                     video and image demos
eval/                     benchmark scripts
scripts/                  weight download (and export, for maintainers)
tests/                    CPU unit tests (pytest)
```

## License

The code is released under the MIT License (see `LICENSE`). The model weights
are for **non-commercial research use only**: they were trained on datasets
(including AGORA, BEDLAM and UBody) and the SMPL-X body model, whose licences
restrict commercial use. Third-party components keep their own licences:
[SMPL-X](https://smpl-x.is.tue.mpg.de/modellicense.html),
[C-RADIOv4](https://huggingface.co/nvidia/C-RADIOv4-SO400M),
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0),
[MediaPipe](https://github.com/google-ai-edge/mediapipe) and ViTPose.

## Citation

```bibtex
@article{peart2026cadence,
  title   = {{CADENCE}: Temporally Coherent Whole-Body Human Mesh Recovery
             that Preserves Expressive Hand Motion},
  author  = {Peart, Keniel and Chauhan, Jagmohan and Bodala, Indu P. and Vishwakarma, Shelly},
  journal = {arXiv preprint arXiv:2611.26783},
  year    = {2026}
}
```

## Acknowledgements

We build on [C-RADIO](https://github.com/NVlabs/RADIO), [SMPL-X](https://smpl-x.is.tue.mpg.de),
[ViTPose](https://github.com/ViTAE-Transformer/ViTPose), [HaMeR](https://github.com/geopavlakos/hamer),
[MediaPipe](https://github.com/google-ai-edge/mediapipe) and [Ultralytics](https://github.com/ultralytics/ultralytics).
This work used the IRIDIS X High Performance Computing Facility and the
Southampton-Wolfson AI Research Machine (SWARM) GPU cluster at the University of Southampton.
