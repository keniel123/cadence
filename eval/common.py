"""Shared helpers for the benchmark scripts."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cadence import CadencePipeline  # noqa: E402
from cadence.geometry import normalize_rot6d, procrustes_align  # noqa: E402,F401


def add_model_args(ap: argparse.ArgumentParser, hands: bool = True):
    ap.add_argument("--weights", default=str(REPO / "weights"))
    ap.add_argument("--smplx", default=str(REPO / "body_models"))
    if hands:
        ap.add_argument("--no-hands", action="store_true", help="evaluate without the hand pathway")
        ap.add_argument("--hand-keypoints", choices=["vitpose", "mediapipe"], default="vitpose")


def load_pipeline(args, hands: bool = True, temporal: bool = False) -> CadencePipeline:
    use_hands = hands and not getattr(args, "no_hands", True)
    return CadencePipeline.from_pretrained(args.weights, args.smplx, hand=use_hands, temporal=temporal,
                                           hand_keypoints=getattr(args, "hand_keypoints", "vitpose"))


def mesh(pipe: CadencePipeline, z) -> np.ndarray:
    """(341,) or (1,341) parameters -> (10475, 3) pelvis-relative vertices in metres."""
    z = torch.as_tensor(np.asarray(z, np.float32)).reshape(1, -1)
    v, _ = pipe.mesh(normalize_rot6d(z).numpy())
    return v[0, :10475]


def smplx_mesh(pipe: CadencePipeline, params: dict) -> np.ndarray:
    """Ground-truth SMPL-X (axis-angle dict) -> (10475, 3) vertices, same frame as ``mesh``."""
    from cadence.smplx_utils import smplx_forward
    dev = pipe.device
    t = lambda k, n: torch.as_tensor(np.asarray(params.get(k, np.zeros(n)), np.float32)).reshape(1, n).to(dev)
    j, v = smplx_forward(pipe.smplx, t("global_orient", 3), t("body_pose", 63), t("lhand_pose", 45),
                         t("rhand_pose", 45), t("jaw_pose", 3), t("shape", 10), torch.zeros(1, 10, device=dev))
    return (v - j[:, :1])[0, :10475].detach().cpu().numpy()


def pa_err(pred: np.ndarray, gt: np.ndarray) -> float:
    """Procrustes-aligned mean Euclidean error in millimetres."""
    return float(np.linalg.norm(procrustes_align(pred, gt) - gt, axis=-1).mean() * 1000)


def mean_err(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.linalg.norm(pred - gt, axis=-1).mean() * 1000)


def read_ply_vertices(path, n: int = 10475) -> np.ndarray:
    """First ``n`` vertices (float32 x, y, z) of a binary PLY file."""
    data = Path(path).read_bytes()
    start = data.find(b"end_header\n") + len(b"end_header\n")
    return np.frombuffer(data[start:start + n * 12], dtype="<f4").reshape(n, 3).copy()
