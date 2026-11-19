"""Download the CADENCE weights into ``weights/``.

    python scripts/download_weights.py

Fetches the three CADENCE checkpoints from the Hugging Face Hub and the
MediaPipe hand landmarker from Google. The C-RADIOv4 backbone and the YOLO
person detector are downloaded automatically on first use. SMPL-X must be
downloaded manually (licence registration): see the README.
"""
import argparse
import urllib.request
from pathlib import Path

HF_REPO = "keniel123/cadence"
FILES = ["cadence_per_frame.pt", "hand_pathway.pt", "temporal_refiner.pt"]
MEDIAPIPE_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                 "hand_landmarker/float16/latest/hand_landmarker.task")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="weights")
    ap.add_argument("--repo", default=HF_REPO, help="Hugging Face model repository")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    for name in FILES:
        if (out / name).exists():
            print(f"[skip] {name} already present")
            continue
        hf_hub_download(args.repo, name, local_dir=out)
        print(f"[ok] {name}")

    task = out / "hand_landmarker.task"
    if not task.exists():
        urllib.request.urlretrieve(MEDIAPIPE_URL, task)
        print(f"[ok] {task.name}")


if __name__ == "__main__":
    main()
