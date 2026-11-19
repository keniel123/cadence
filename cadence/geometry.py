"""Rotation conversions and rigid alignment.

The 6-D <-> axis-angle conversion follows the routines used to train CADENCE
(adapted from torchgeometry / SMPLer-X) so that results match the released
checkpoints exactly.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .constants import ROTATION_SLICES


# ---------------------------------------------------------------------------
# 6-D rotations
# ---------------------------------------------------------------------------

def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """(..., 6) row-major 6-D rotations -> (..., 3, 3) rotation matrices (Gram-Schmidt)."""
    shape = x.shape[:-1]
    x = x.reshape(-1, 3, 2)
    b1 = F.normalize(x[:, :, 0], eps=1e-6)
    a2 = x[:, :, 1]
    b2 = F.normalize(a2 - torch.einsum("bi,bi->b", b1, a2).unsqueeze(-1) * b1, eps=1e-6)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1).reshape(*shape, 3, 3)


def rot6d_to_axis_angle(x: torch.Tensor) -> torch.Tensor:
    """(N, 6) or (..., 6) 6-D rotations -> (N, 3) axis-angle vectors."""
    rotmat = rot6d_to_rotmat(x.reshape(-1, 6))
    pad = torch.zeros(rotmat.shape[0], 3, 1, device=x.device, dtype=x.dtype)
    aa = _rotmat34_to_axis_angle(torch.cat([rotmat, pad], dim=2)).reshape(-1, 3)
    aa[torch.isnan(aa)] = 0.0
    return aa


def normalize_rot6d(z: torch.Tensor) -> torch.Tensor:
    """Re-orthonormalise every rotation block of a packed (..., 341) vector."""
    out = z.clone()
    for sl in ROTATION_SLICES.values():
        x = z[..., sl]
        shp = x.shape
        x = x.reshape(*shp[:-1], -1, 3, 2)
        b1 = F.normalize(x[..., 0], dim=-1, eps=1e-6)
        a2 = x[..., 1]
        b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-6)
        out[..., sl] = torch.stack([b1, b2], dim=-1).reshape(shp)
    return out


def _rotmat34_to_axis_angle(rotation_matrix: torch.Tensor) -> torch.Tensor:
    """(N, 3, 4) rotation matrices -> (N, 3) axis-angle, via quaternions."""
    return _quaternion_to_axis_angle(_rotmat34_to_quaternion(rotation_matrix))


def _quaternion_to_axis_angle(quaternion: torch.Tensor) -> torch.Tensor:
    """(..., 4) quaternions (w, x, y, z) -> (..., 3) axis-angle (ceres convention)."""
    q1, q2, q3 = quaternion[..., 1], quaternion[..., 2], quaternion[..., 3]
    sin_squared_theta = q1 * q1 + q2 * q2 + q3 * q3
    sin_theta = torch.sqrt(sin_squared_theta)
    cos_theta = quaternion[..., 0]
    two_theta = 2.0 * torch.where(cos_theta < 0.0,
                                  torch.atan2(-sin_theta, -cos_theta),
                                  torch.atan2(sin_theta, cos_theta))
    k = torch.where(sin_squared_theta > 0.0, two_theta / sin_theta,
                    2.0 * torch.ones_like(sin_theta))
    angle_axis = torch.zeros_like(quaternion)[..., :3]
    angle_axis[..., 0] += q1 * k
    angle_axis[..., 1] += q2 * k
    angle_axis[..., 2] += q3 * k
    return angle_axis


def _rotmat34_to_quaternion(rotation_matrix: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """(N, 3, 4) rotation matrices -> (N, 4) quaternions (pyquaternion algorithm)."""
    rmat_t = torch.transpose(rotation_matrix, 1, 2)

    mask_d2 = rmat_t[:, 2, 2] < eps
    mask_d0_d1 = rmat_t[:, 0, 0] > rmat_t[:, 1, 1]
    mask_d0_nd1 = rmat_t[:, 0, 0] < -rmat_t[:, 1, 1]

    t0 = 1 + rmat_t[:, 0, 0] - rmat_t[:, 1, 1] - rmat_t[:, 2, 2]
    q0 = torch.stack([rmat_t[:, 1, 2] - rmat_t[:, 2, 1], t0,
                      rmat_t[:, 0, 1] + rmat_t[:, 1, 0], rmat_t[:, 2, 0] + rmat_t[:, 0, 2]], -1)
    t1 = 1 - rmat_t[:, 0, 0] + rmat_t[:, 1, 1] - rmat_t[:, 2, 2]
    q1 = torch.stack([rmat_t[:, 2, 0] - rmat_t[:, 0, 2], rmat_t[:, 0, 1] + rmat_t[:, 1, 0],
                      t1, rmat_t[:, 1, 2] + rmat_t[:, 2, 1]], -1)
    t2 = 1 - rmat_t[:, 0, 0] - rmat_t[:, 1, 1] + rmat_t[:, 2, 2]
    q2 = torch.stack([rmat_t[:, 0, 1] - rmat_t[:, 1, 0], rmat_t[:, 2, 0] + rmat_t[:, 0, 2],
                      rmat_t[:, 1, 2] + rmat_t[:, 2, 1], t2], -1)
    t3 = 1 + rmat_t[:, 0, 0] + rmat_t[:, 1, 1] + rmat_t[:, 2, 2]
    q3 = torch.stack([t3, rmat_t[:, 1, 2] - rmat_t[:, 2, 1],
                      rmat_t[:, 2, 0] - rmat_t[:, 0, 2], rmat_t[:, 0, 1] - rmat_t[:, 1, 0]], -1)

    mask_c0 = (mask_d2.float() * mask_d0_d1.float()).view(-1, 1).type_as(q0)
    mask_c1 = (mask_d2.float() * (1 - mask_d0_d1.float())).view(-1, 1).type_as(q1)
    mask_c2 = ((1 - mask_d2.float()) * mask_d0_nd1.float()).view(-1, 1).type_as(q2)
    mask_c3 = ((1 - mask_d2.float()) * (1 - mask_d0_nd1.float())).view(-1, 1).type_as(q3)

    q = q0 * mask_c0 + q1 * mask_c1 + q2 * mask_c2 + q3 * mask_c3
    q /= torch.sqrt(t0.repeat(4, 1).t() * mask_c0 + t1.repeat(4, 1).t() * mask_c1
                    + t2.repeat(4, 1).t() * mask_c2 + t3.repeat(4, 1).t() * mask_c3)
    return q * 0.5


# ---------------------------------------------------------------------------
# Alignment (evaluation)
# ---------------------------------------------------------------------------

def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Similarity-align ``pred`` (N, 3) onto ``gt`` (N, 3): scale, rotation, translation."""
    mu_p, mu_g = pred.mean(0), gt.mean(0)
    pc, gc = pred - mu_p, gt - mu_g
    h = pc.T @ gc
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    s = np.trace(r @ h) / (np.trace(pc.T @ pc) + 1e-12)
    return s * (pc @ r.T) + mu_g
