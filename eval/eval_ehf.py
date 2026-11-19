"""EHF whole-body evaluation (SMPLer-X protocol).

    python eval/eval_ehf.py --data /path/to/EHF

Reports, in millimetres:
    P-MVE   all / hand / face   Procrustes-aligned vertex error (hand and face
                                aligned separately)
    MVE     all / hand / face   pelvis-, wrist- and neck-translated vertex error
    P-MPJPE body / hand         Procrustes-aligned joint error (body = first 14
                                SMPL-X regressor joints, per-hand 15 joints)

Hand crops use the EHF hand boxes; hand keypoints come from ViTPose+.

Data: ``EHF.json`` (COCO-style body/hand boxes), ``<id>_align.ply`` meshes and
``<id>_img.{jpg,png}`` images in one folder.
"""
import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from common import add_model_args, load_pipeline, mesh, pa_err, mean_err, read_ply_vertices

EHF_CAMERA_ROTATION = np.array([-2.98747896, 0.01172457, -0.05704687])   # Rodrigues
PELVIS, LWRIST, RWRIST, NECK = 0, 20, 21, 12


def xywh_to_xyxy(b):
    return None if not b or b[2] <= 0 else np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], np.float32)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    add_model_args(ap)
    args = ap.parse_args()
    root = Path(args.data)
    pipe = load_pipeline(args)

    jreg = pipe.smplx.J_regressor.float().cpu().numpy()
    j14, lhj, rhj = jreg[:14], jreg[25:40], jreg[40:55]
    smplx_dir = Path(args.smplx) / "smplx"
    mano = pickle.load(open(smplx_dir / "MANO_SMPLX_vertex_ids.pkl", "rb"), encoding="latin1")
    hand_ids = {LWRIST: np.asarray(mano["left_hand"]), RWRIST: np.asarray(mano["right_hand"])}
    face_ids = np.load(smplx_dir / "SMPL-X__FLAME_vertex_ids.npy")
    cam_r = cv2.Rodrigues(EHF_CAMERA_ROTATION)[0]

    ann = json.load(open(root / "EHF.json"))
    files = {im["id"]: im["file_name"] for im in ann["images"]}
    m = {k: [] for k in ("pa_all", "pa_hand", "pa_face", "mve_all", "mve_hand", "mve_face", "pj_body", "pj_hand")}
    for a in ann["annotations"]:
        name = files[a["image_id"]].replace("EHF/", "")
        sid = name.split("_")[0]
        img = cv2.imread(str(root / name)) if (root / name).exists() else cv2.imread(str(root / f"{sid}_img.png"))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        box = xywh_to_xyxy(a["body_bbox"])
        z = pipe.estimate_body(rgb, box)
        z = pipe.refine_hands(rgb, box, z, (xywh_to_xyxy(a.get("lefthand_bbox")),
                                            xywh_to_xyxy(a.get("righthand_bbox"))))
        pv = mesh(pipe, z.cpu().numpy())
        gv = (cam_r @ read_ply_vertices(root / f"{sid}_align.ply").T).T

        m["pa_all"].append(pa_err(pv, gv))
        m["mve_all"].append(mean_err(pv - (jreg @ pv)[PELVIS] + (jreg @ gv)[PELVIS], gv))
        pa_h, mve_h = [], []
        for wrist, ids in hand_ids.items():
            pa_h.append(pa_err(pv[ids], gv[ids]))
            mve_h.append(mean_err(pv[ids] - (jreg @ pv)[wrist] + (jreg @ gv)[wrist], gv[ids]))
        m["pa_hand"].append(np.mean(pa_h)); m["mve_hand"].append(np.mean(mve_h))
        m["pa_face"].append(pa_err(pv[face_ids], gv[face_ids]))
        m["mve_face"].append(mean_err(pv[face_ids] - (jreg @ pv)[NECK] + (jreg @ gv)[NECK], gv[face_ids]))
        m["pj_body"].append(pa_err(j14 @ pv, j14 @ gv))
        m["pj_hand"].append(np.mean([pa_err(j @ pv, j @ gv) for j in (lhj, rhj)]))

    print(f"\nEHF, {len(m['pa_all'])} samples ({'per-frame only' if args.no_hands else 'with hand pathway'})")
    for k, v in m.items():
        print(f"  {k:<9} {np.mean(v):7.2f}")


if __name__ == "__main__":
    main()
