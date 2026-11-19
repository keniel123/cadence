"""Lightweight mesh overlay (OpenCV painter's algorithm, no OpenGL needed)."""
import cv2
import numpy as np

from .crops import project_to_image

MESH_COLOR = (200, 170, 160)   # BGR


def render_overlay(image_bgr: np.ndarray, verts_rr: np.ndarray, faces: np.ndarray,
                   cam: np.ndarray, person_box, scale: float = 1.0) -> np.ndarray:
    """Draw a shaded SMPL-X mesh over ``image_bgr``.

    ``verts_rr`` are pelvis-relative vertices, ``cam`` the weak-perspective camera
    and ``person_box`` the box the crop was cut from (in original-image pixels).
    ``scale`` converts original-image pixels to ``image_bgr`` pixels.
    """
    v2d = project_to_image(verts_rr, cam, person_box) * scale
    tri = verts_rr[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-8
    light = np.array([0.0, 0.3, 1.0]); light /= np.linalg.norm(light)
    shade = np.clip(0.3 + 0.6 * np.clip(n @ -light, 0, 1), 0, 1)
    base = np.array(MESH_COLOR, np.float32)
    out = image_bgr.copy()
    for fi in np.argsort(-tri[:, :, 2].mean(1)):          # far to near
        cv2.fillConvexPoly(out, v2d[faces[fi]].astype(np.int32),
                           (base * shade[fi]).clip(0, 255).tolist(), lineType=cv2.LINE_AA)
    return out
