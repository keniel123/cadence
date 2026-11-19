"""EMDB evaluation (in-the-wild body).

    python eval/eval_emdb.py --data /path/to/emdb/val --images /path/to/emdb/images

Reports, in millimetres: PA-MPVPE and MPVPE (pelvis-translated) over all
vertices, PA-MPJPE / MPJPE on the 14-joint set and PA-MPJPE on the first 22
SMPL-X joints. Prediction and ground truth both go through SMPL-X forward
kinematics, so the joint sets match.

Data: a folder of per-frame ``.npz`` files with SMPL-X parameters, ``bbox``,
``body_valid`` and ``img_path``, plus the image root.
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import torch

from common import add_model_args, load_pipeline, mesh, pa_err, mean_err, smplx_mesh
from cadence.constants import SMPLX_TO_J14


def find_image(img_path, root: Path):
    p = str(img_path)
    if "frame_data/EMDB/" in p:
        c = root / p.split("frame_data/EMDB/")[-1]
        if c.exists():
            return str(c)
    c = root.joinpath(*Path(p).parts[-4:])
    return str(c) if c.exists() else None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--stride", type=int, default=2, help="evaluate every n-th frame")
    add_model_args(ap, hands=False)
    args = ap.parse_args()
    pipe = load_pipeline(args, hands=False)
    jreg = pipe.smplx.J_regressor.float().cpu().numpy()

    m = {k: [] for k in ("pa_mpvpe", "mpvpe", "pa_mpjpe14", "mpjpe14", "pa_mpjpe22")}
    missing = 0
    for fp in sorted(glob.glob(str(Path(args.data) / "*.npz")))[:: args.stride]:
        d = np.load(fp, allow_pickle=True)
        if not bool(d["body_valid"]):
            continue
        ip = find_image(d["img_path"], Path(args.images))
        img = cv2.imread(ip) if ip else None
        if img is None:
            missing += 1
            continue
        z = pipe.estimate_body(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), np.asarray(d["bbox"], np.float32))
        pv = mesh(pipe, z.cpu().numpy())
        gv = smplx_mesh(pipe, {k: d[k] for k in ("global_orient", "body_pose", "lhand_pose",
                                                 "rhand_pose", "jaw_pose", "shape")})
        m["pa_mpvpe"].append(pa_err(pv, gv))
        m["mpvpe"].append(mean_err(pv - (jreg @ pv)[0] + (jreg @ gv)[0], gv))
        pj, gj = jreg @ pv, jreg @ gv
        m["pa_mpjpe14"].append(pa_err(pj[SMPLX_TO_J14], gj[SMPLX_TO_J14]))
        m["mpjpe14"].append(mean_err(pj[SMPLX_TO_J14] - pj[0], gj[SMPLX_TO_J14] - gj[0]))
        m["pa_mpjpe22"].append(pa_err(pj[:22], gj[:22]))

    print(f"\nEMDB, {len(m['pa_mpvpe'])} frames (missing images: {missing})")
    for k, v in m.items():
        print(f"  {k:<11} {np.mean(v):7.2f}")


if __name__ == "__main__":
    main()
