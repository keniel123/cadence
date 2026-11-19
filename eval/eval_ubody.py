"""UBody evaluation (expressive upper-body video).

    python eval/eval_ubody.py --root /path/to/ubody --scenes SignLanguage
    python eval/eval_ubody.py --root /path/to/ubody                    # all scenes

Reports, in millimetres: body PA-MPJPE / MPJPE (14 joints), whole-body PA-PVE and
PVE (pelvis-translated), and hand PA-PVE / PVE (MANO vertices, wrist-translated).
Hand boxes come from the projected hand joints of the per-frame estimate, as at
inference time.

Data (official layout):
    <root>/annotations/<Scene>/{keypoint_annotation,smplx_annotation}.json
    <root>/videos/<Scene>/<video>.mp4
"""
import argparse
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from common import add_model_args, load_pipeline, mesh, pa_err, mean_err, smplx_mesh
from cadence.constants import SMPLX_TO_J14

LWRIST, RWRIST = 20, 21


def frames_of(video: Path, wanted):
    cap, out, i = cv2.VideoCapture(str(video)), {}, 0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        i += 1                              # UBody frame ids are 1-based
        if i in wanted:
            out[i] = frame
    cap.release()
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--max-per-video", type=int, default=60)
    add_model_args(ap)
    args = ap.parse_args()
    root = Path(args.root)
    pipe = load_pipeline(args)
    jreg = pipe.smplx.J_regressor.float().cpu().numpy()
    mano = pickle.load(open(Path(args.smplx) / "smplx" / "MANO_SMPLX_vertex_ids.pkl", "rb"), encoding="latin1")
    hand_ids = {LWRIST: np.asarray(mano["left_hand"]), RWRIST: np.asarray(mano["right_hand"])}

    m = defaultdict(list)
    scenes = args.scenes or sorted(os.listdir(root / "annotations"))
    for scene in scenes:
        adir = root / "annotations" / scene
        if not (adir / "keypoint_annotation.json").exists():
            continue
        kp = json.load(open(adir / "keypoint_annotation.json"))
        smplx_ann = json.load(open(adir / "smplx_annotation.json"))
        file_of = {im["id"]: im["file_name"] for im in kp["images"]}
        per_video = defaultdict(list)
        for a in kp["annotations"]:
            fn = file_of.get(a["image_id"])
            if fn is None or str(a["id"]) not in smplx_ann:
                continue
            per_video["/".join(fn.split("/")[:-1])].append(
                (int(os.path.splitext(fn.split("/")[-1])[0]), a["bbox"], str(a["id"]), a.get("focal"), a.get("princpt")))
        for vid, anns in per_video.items():
            anns = sorted(anns)[: args.max_per_video]
            frames = frames_of(root / "videos" / f"{vid}.mp4", {a[0] for a in anns})
            for fidx, b, aid, focal, princpt in anns:
                if fidx not in frames:
                    continue
                rgb = cv2.cvtColor(frames[fidx], cv2.COLOR_BGR2RGB)
                box = np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], np.float32)
                z = pipe.estimate_body(rgb, box, focal=focal, princpt=princpt)
                z = pipe.refine_hands(rgb, box, z)
                pv = mesh(pipe, z.cpu().numpy())
                gp = smplx_ann[aid]["smplx_param"]
                gv = smplx_mesh(pipe, {"global_orient": gp["root_pose"], "body_pose": gp["body_pose"],
                                       "lhand_pose": gp["lhand_pose"], "rhand_pose": gp["rhand_pose"],
                                       "jaw_pose": gp["jaw_pose"], "shape": gp["shape"]})
                pj, gj = jreg @ pv, jreg @ gv
                m["body_pa_mpjpe"].append(pa_err(pj[SMPLX_TO_J14], gj[SMPLX_TO_J14]))
                m["body_mpjpe"].append(mean_err(pj[SMPLX_TO_J14] - pj[0], gj[SMPLX_TO_J14] - gj[0]))
                m["all_pa_pve"].append(pa_err(pv, gv))
                m["all_pve"].append(mean_err(pv - pj[0] + gj[0], gv))
                for wrist, ids in hand_ids.items():
                    m["hand_pa_pve"].append(pa_err(pv[ids], gv[ids]))
                    m["hand_pve"].append(mean_err(pv[ids] - pj[wrist] + gj[wrist], gv[ids]))
        print(f"  [{scene}] {len(m['body_pa_mpjpe'])} frames so far", flush=True)

    print(f"\nUBody, {len(m['body_pa_mpjpe'])} frames, {len(scenes)} scene(s)")
    for k, v in m.items():
        print(f"  {k:<14} {np.mean(v):7.2f}")


if __name__ == "__main__":
    main()
