"""SMPL-X forward kinematics for packed 341-d parameter vectors."""
from pathlib import Path
from typing import Dict, Tuple

import torch

from . import constants as C
from .geometry import rot6d_to_axis_angle


def make_smplx_layer(model_dir, device, num_expression_coeffs: int = 10):
    """Neutral SMPL-X layer (``model_dir`` must contain ``smplx/SMPLX_NEUTRAL.npz``)."""
    import smplx

    model_dir = Path(model_dir)
    if not (model_dir / "smplx" / "SMPLX_NEUTRAL.npz").is_file():
        raise FileNotFoundError(
            f"SMPL-X model not found under {model_dir}/smplx/. Download SMPLX_NEUTRAL.npz "
            "from https://smpl-x.is.tue.mpg.de (registration required); see README.")
    layer = smplx.create(str(model_dir), model_type="smplx", gender="neutral",
                         use_face_contour=True, num_betas=10,
                         num_expression_coeffs=num_expression_coeffs, use_pca=False, ext="npz")
    return layer.eval().to(device)


def _aa(rot6d: torch.Tensor, batch: int, n_joints: int, upcast: bool = True) -> torch.Tensor:
    x = rot6d.float() if upcast else rot6d
    return rot6d_to_axis_angle(x).reshape(batch, n_joints * 3)


def smplx_forward(layer, orient, body, lhand, rhand, jaw, shape, expr) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run SMPL-X from axis-angle inputs. Returns ``(joints, vertices)`` in metres."""
    b = orient.shape[0]
    zeros = torch.zeros(b, 3, device=orient.device)
    out = layer(global_orient=orient, body_pose=body, left_hand_pose=lhand, right_hand_pose=rhand,
                jaw_pose=jaw, leye_pose=zeros, reye_pose=zeros, betas=shape, expression=expr)
    return out.joints, out.vertices


def fk_from_z(layer, z: torch.Tensor, root_relative: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packed (B, 341) parameters -> ``(joints (B,J,3), vertices (B,V,3))``.

    With ``root_relative=True`` both are expressed relative to the pelvis, which is
    the frame the weak-perspective camera ``z[:, 338:341]`` projects.
    """
    b = z.shape[0]
    joints, verts = smplx_forward(
        layer,
        _aa(z[:, C.ORIENT], b, 1), _aa(z[:, C.BODY], b, 21),
        _aa(z[:, C.LHAND], b, 15), _aa(z[:, C.RHAND], b, 15), _aa(z[:, C.JAW], b, 1),
        z[:, C.SHAPE].float(), z[:, C.EXPR].float())
    if root_relative:
        root = joints[:, :1]
        joints, verts = joints - root, verts - root
    return joints, verts


def make_decoder_fk(layer):
    """FK callback used inside the decoder for keypoint-token feedback.

    The decoder calls it after every layer with its current prediction dict
    (6-D rotations) and receives pelvis-relative joints.
    """
    def fk(pred: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Runs inside autocast: keep the incoming dtype (as during training).
        b = pred["body_pose"].shape[0]
        joints, _ = smplx_forward(
            layer,
            _aa(pred["orient"], b, 1, False), _aa(pred["body_pose"], b, 21, False),
            _aa(pred["lhand_pose"], b, 15, False), _aa(pred["rhand_pose"], b, 15, False),
            _aa(pred["jaw_pose"], b, 1, False), pred["shape"], pred["expression"])
        return {"joints_root_rel": joints - joints[:, :1]}
    return fk
