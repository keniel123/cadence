"""Run the per-frame estimator (+ hand pathway) on images.

    python demo/run_images.py --input photos/ --output out/

Every detected person is reconstructed. For each image this writes
``<name>_cadence.jpg`` (mesh overlay) and ``<name>_smplx.npz`` with ``z (N,341)``
and ``boxes (N,4)``, one row per person.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence import CadencePipeline  # noqa: E402
from cadence import constants as C  # noqa: E402
from cadence.render import render_overlay  # noqa: E402

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="image file or folder of images")
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--smplx", default="body_models")
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--hand-keypoints", choices=["vitpose", "mediapipe"], default="vitpose")
    ap.add_argument("--min-confidence", type=float, default=0.4, help="person detection threshold")
    args = ap.parse_args()

    from ultralytics import YOLO
    detector = YOLO("yolo11n.pt")
    pipe = CadencePipeline.from_pretrained(args.weights, args.smplx, hand=not args.no_hands,
                                           temporal=False, hand_keypoints=args.hand_keypoints)
    src = Path(args.input)
    images = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"[skip] cannot read {path}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det = detector(bgr, verbose=False)[0].boxes
        boxes = [d.xyxy[0].cpu().numpy().astype(np.float32) for d in det
                 if int(d.cls[0]) == 0 and float(d.conf[0]) >= args.min_confidence]
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))   # draw far (small) people first
        zs, overlay = [], bgr.copy()
        for box in boxes:
            z = pipe.estimate_frame(rgb, box)
            verts, _ = pipe.mesh(z[None])
            overlay = render_overlay(overlay, verts[0], pipe.faces, z[C.CAM], box)
            zs.append(z)
        cv2.imwrite(str(out_dir / f"{path.stem}_cadence.jpg"), overlay)
        np.savez(out_dir / f"{path.stem}_smplx.npz", z=np.array(zs, np.float32).reshape(-1, C.Z_DIM),
                 boxes=np.array(boxes, np.float32).reshape(-1, 4))
        print(f"[ok] {path.name}: {len(boxes)} person(s)")


if __name__ == "__main__":
    main()
