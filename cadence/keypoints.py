"""2D hand keypoints for the hand pathway.

Two interchangeable sources, both returning 21 points per hand in the hand
crop's normalised [0, 1] frame (wrist, then 4 joints per finger, thumb -> pinky):

* ``ViTPoseHands`` -- ViTPose+ whole-body keypoints (via the ``onepose``
  package) on the full person crop. This is the setting used for the reported
  benchmark numbers.
* ``MediaPipeHands`` -- MediaPipe Hand Landmarker run on each zoomed hand crop.
  More robust when hands are small in the frame (e.g. seated signers).
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .constants import BBOX_EXPAND_RATIO, HAND_CROP_SIZE
from .crops import crop_and_resize, image_points_to_crop

# COCO-WholeBody (133 points): left hand 91..111, right hand 112..132.
_LHAND, _RHAND = slice(91, 112), slice(112, 133)


class ViTPoseHands:
    """Hand keypoints from ViTPose+ (COCO-WholeBody) on the person crop."""

    def __init__(self, model_name: str = "ViTPose+_large_coco_wholebody", device: str = "cuda",
                 min_confidence: float = 0.3, crop_size: int = 384):
        import onepose
        self.model = onepose.create_model(model_name).to(device).eval()
        self.min_confidence, self.crop_size = min_confidence, crop_size

    def __call__(self, rgb: np.ndarray, person_box, lhand_box, rhand_box
                 ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        import cv2
        s = self.crop_size
        crop = crop_and_resize(rgb, person_box, (s, s)).astype(np.uint8)
        res = self.model(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        pts = np.asarray(res["points"], np.float32).reshape(-1, 2)[:133]
        conf = np.asarray(res["confidence"], np.float32).reshape(-1)[:133]
        # crop pixels -> original image pixels
        x1, y1, x2, y2 = person_box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * BBOX_EXPAND_RATIO
        img_pts = np.stack([(cx - side / 2) + pts[:, 0] / s * side,
                            (cy - side / 2) + pts[:, 1] / s * side], 1)
        out = []
        for sl, hand_box in ((_LHAND, lhand_box), (_RHAND, rhand_box)):
            if hand_box is None or conf[sl].mean() < self.min_confidence:
                out.append(None)
            else:
                out.append(image_points_to_crop(img_pts[sl], hand_box))
        return out[0], out[1]


class MediaPipeHands:
    """Hand keypoints from MediaPipe Hand Landmarker on each zoomed hand crop."""

    def __init__(self, task_path: str, min_detection_confidence: float = 0.2):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not Path(task_path).is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {task_path} (see scripts/download_weights.py)")
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_path)), num_hands=1,
            min_hand_detection_confidence=min_detection_confidence))

    def _one(self, rgb, hand_box):
        import mediapipe as mp
        if hand_box is None:
            return None
        crop = crop_and_resize(rgb, hand_box, (HAND_CROP_SIZE, HAND_CROP_SIZE)).astype(np.uint8)
        res = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        if not res.hand_landmarks:
            return None
        return np.array([[p.x, p.y] for p in res.hand_landmarks[0]], np.float32)

    def __call__(self, rgb, person_box, lhand_box, rhand_box):
        return self._one(rgb, lhand_box), self._one(rgb, rhand_box)
