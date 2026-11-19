"""Run CADENCE on a video (or a folder of videos).

    python demo/run_video.py --input clip.mp4 --output out/

For each video this writes
    <name>_cadence.mp4   side-by-side [input | mesh overlay]
    <name>_smplx.npz     per-frame SMPL-X parameters:
                         z_per_frame (T,341)  after the per-frame estimator + hand pathway
                         z_final     (T,341)  after the temporal refiner
                         boxes (T,4), fps
See cadence/constants.py for the 341-d layout.

Stages can be switched off with --no-hands and --no-temporal. The tracked
subject is the largest detected person in each frame.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence import CadencePipeline  # noqa: E402
from cadence import constants as C  # noqa: E402
from cadence.render import render_overlay  # noqa: E402

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")


def read_video(path: str):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def detect_people(detector, frames, conf: float = 0.4) -> np.ndarray:
    """Largest person box per frame; frames without a detection reuse the last box."""
    h, w = frames[0].shape[:2]
    last = np.array([w * 0.25, 0, w * 0.75, h], np.float32)
    boxes = []
    for frame in frames:
        best, area = None, 0.0
        for d in detector(frame, verbose=False)[0].boxes:
            if int(d.cls[0]) != 0 or float(d.conf[0]) < conf:
                continue
            x1, y1, x2, y2 = d.xyxy[0].cpu().numpy()
            if (x2 - x1) * (y2 - y1) > area:
                area, best = (x2 - x1) * (y2 - y1), np.array([x1, y1, x2, y2], np.float32)
        last = best if best is not None else last
        boxes.append(last)
    return np.stack(boxes)


def smooth_boxes(boxes: np.ndarray, window: int = 11) -> np.ndarray:
    """Moving average of box corners (reduces crop jitter)."""
    half = window // 2
    return np.stack([boxes[max(0, i - half):i + half + 1].mean(0) for i in range(len(boxes))]).astype(np.float32)


def smooth_cameras(cams: np.ndarray) -> np.ndarray:
    """Median then moving-average filter on the weak-perspective camera; scale is smoothed harder."""
    c = cams.astype(np.float64).copy()
    for j in range(3):
        c[:, j] = median_filter(c[:, j], size=5, mode="nearest")
    c = uniform_filter1d(c, size=7, axis=0, mode="nearest")
    c[:, 2] = uniform_filter1d(c[:, 2], size=15, axis=0, mode="nearest")
    return c.astype(np.float32)


def process(path: str, out_dir: Path, pipe: CadencePipeline, detector, render_height: int):
    frames, fps = read_video(path)
    if not frames:
        print(f"[skip] no frames in {path}")
        return
    boxes = smooth_boxes(detect_people(detector, frames))

    z = np.stack([pipe.estimate_frame(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), b) for f, b in zip(frames, boxes)])
    z[:, C.CAM] = smooth_cameras(z[:, C.CAM])
    z_final = pipe.refine_sequence(z)

    name = Path(path).stem
    np.savez(out_dir / f"{name}_smplx.npz", z_per_frame=z, z_final=z_final, boxes=boxes, fps=fps)

    h, w = frames[0].shape[:2]
    dh, dw = render_height, int(round(w * render_height / h / 2)) * 2
    verts, _ = pipe.mesh(z_final)
    writer = cv2.VideoWriter(str(out_dir / f"{name}_cadence.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * dw, dh))
    for frame, v, zf, box in zip(frames, verts, z_final, boxes):
        bg = cv2.resize(frame, (dw, dh))
        writer.write(np.concatenate([bg, render_overlay(bg, v, pipe.faces, zf[C.CAM], box, dh / h)], 1))
    writer.release()
    print(f"[ok] {name}: {len(frames)} frames -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file or folder of videos")
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--smplx", default="body_models", help="folder containing smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--no-hands", action="store_true", help="skip the high-resolution hand pathway")
    ap.add_argument("--no-temporal", action="store_true", help="skip the temporal refiner")
    ap.add_argument("--hand-keypoints", choices=["vitpose", "mediapipe"], default="vitpose",
                    help="2D hand keypoint source for the hand pathway (default: vitpose, as in the paper)")
    ap.add_argument("--hand-padding", type=float, default=C.DEFAULT_HAND_BOX_PADDING)
    ap.add_argument("--render-height", type=int, default=480)
    args = ap.parse_args()

    from ultralytics import YOLO
    detector = YOLO("yolo11n.pt")   # downloaded by ultralytics on first use
    pipe = CadencePipeline.from_pretrained(args.weights, args.smplx, hand=not args.no_hands,
                                           temporal=not args.no_temporal, hand_keypoints=args.hand_keypoints,
                                           hand_box_padding=args.hand_padding)
    src = Path(args.input)
    videos = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in videos:
        process(str(v), out_dir, pipe, detector, args.render_height)


if __name__ == "__main__":
    main()
