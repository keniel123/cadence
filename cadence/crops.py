"""Image cropping, CLIFF-style box conditioning, and crop <-> image projection.

All boxes are ``(x1, y1, x2, y2)`` in original-image pixels. Crops are square,
centred on the box, and expanded by ``BBOX_EXPAND_RATIO`` (1.2) before resizing,
which is the geometry the released weights were trained with.
"""
from typing import Optional, Tuple

import cv2
import numpy as np

from .constants import BBOX_EXPAND_RATIO, DEFAULT_HAND_BOX_PADDING, INPUT_H, INPUT_SIZE, INPUT_W


def crop_and_resize(img: np.ndarray, box, target_hw: Tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """Cut a square, 1.2x-expanded crop around ``box`` and resize it to ``target_hw``.

    Regions outside the image are zero-padded. Returns an array with the same
    dtype and channel order as ``img``.
    """
    img_h, img_w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(max(x2 - x1, y2 - y1) * BBOX_EXPAND_RATIO, 10.0)
    x1i, y1i = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2i, y2i = int(round(cx + side / 2)), int(round(cy + side / 2))
    pl, pt = max(0, -x1i), max(0, -y1i)
    pr, pb = max(0, x2i - img_w), max(0, y2i - img_h)
    if pl or pt or pr or pb:
        img = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        x1i += pl; y1i += pt; x2i += pl; y2i += pt
    crop = img[y1i:y2i, x1i:x2i]
    if crop.size == 0:
        crop = np.zeros((int(side), int(side), 3), dtype=img.dtype)
    th, tw = target_hw
    return cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LANCZOS4)


def bbox_info(box, img_h: int, img_w: int,
              focal: Optional[Tuple[float, float]] = None,
              princpt: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """CLIFF-style conditioning vector ``[ray_x, ray_y, ray_z, scale]`` for a person box.

    It tells the decoder where the crop sits in the full frame, which helps it
    resolve global orientation and the weak-perspective camera. Without known
    intrinsics the focal length defaults to the image diagonal and the principal
    point to the image centre.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw, bh = max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)
    fx = fy = float(np.sqrt(float(img_w) ** 2 + float(img_h) ** 2))
    if focal is not None and float(focal[0]) >= 1.0:
        fx = float(focal[0]); fy = float(focal[1]) if len(focal) > 1 else fx
    px, py = img_w / 2.0, img_h / 2.0
    if princpt is not None and (abs(float(princpt[0])) >= 1.0 or abs(float(princpt[1])) >= 1.0):
        px, py = float(princpt[0]), float(princpt[1])
    ray = np.array([(cx - px) / fx, (cy - py) / fy, 1.0], np.float32)
    ray /= max(np.linalg.norm(ray), 1e-8)
    return np.array([ray[0], ray[1], ray[2], np.sqrt(bw * bh) / fx], np.float32)


def _box_geometry(box) -> Tuple[float, float, float]:
    """Centre and side length of the square crop that ``crop_and_resize`` cuts."""
    x1, y1, x2, y2 = box
    side = max((x2 - x1) * BBOX_EXPAND_RATIO, (y2 - y1) * BBOX_EXPAND_RATIO, 10.0)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, side


def project_to_image(points_rr: np.ndarray, cam: np.ndarray, box) -> np.ndarray:
    """Project root-relative 3D points into original-image pixels.

    ``cam = (tx, ty, s)`` is CADENCE's weak-perspective camera in crop NDC.
    """
    tx, ty, s = cam
    u = (s * points_rr[:, 0] + tx + 1) / 2 * INPUT_W
    v = (s * points_rr[:, 1] + ty + 1) / 2 * INPUT_H
    cx, cy, side = _box_geometry(box)
    return np.stack([(cx - side / 2) + u * (side / INPUT_W),
                     (cy - side / 2) + v * (side / INPUT_H)], 1)


def hand_box_from_joints(joints_2d: np.ndarray, pad: float = DEFAULT_HAND_BOX_PADDING) -> np.ndarray:
    """Square image-space box around projected hand joints.

    ``pad`` scales the tight joint extent; ``crop_and_resize`` then adds its
    fixed 1.2x margin, so the default field of view is 1.92x the joint extent.
    """
    if not np.isfinite(pad) or pad < 1.0:
        raise ValueError(f"hand padding must be finite and >= 1.0, got {pad!r}")
    joints_2d = np.asarray(joints_2d, dtype=np.float32)
    if joints_2d.ndim != 2 or joints_2d.shape[1] != 2 or len(joints_2d) == 0:
        raise ValueError(f"expected hand joints with shape (N, 2), got {joints_2d.shape}")
    if not np.isfinite(joints_2d).all():
        raise ValueError("hand joints contain NaN or infinite coordinates")
    lo, hi = joints_2d.min(0), joints_2d.max(0)
    centre, half = (lo + hi) / 2, max((hi - lo).max() / 2 * pad, 12.0)
    return np.array([centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half], np.float32)


def image_points_to_crop(points: np.ndarray, box) -> np.ndarray:
    """Image-pixel points (N, 2) -> normalised [0, 1] coordinates of ``box``'s crop."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1], 10.0) * BBOX_EXPAND_RATIO
    return np.stack([(points[:, 0] - (cx - side / 2)) / side,
                     (points[:, 1] - (cy - side / 2)) / side], 1).astype(np.float32)
