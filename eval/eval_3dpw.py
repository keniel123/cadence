"""3DPW test evaluation (14-joint body protocol), optionally with the temporal refiner.

    python eval/eval_3dpw.py --root /path/to/3dpw              # per-frame
    python eval/eval_3dpw.py --root /path/to/3dpw --temporal   # + temporal refiner

Reports frame-weighted PA-MPJPE, MPJPE (pelvis-relative, 14 joints) and
acceleration error, all in millimetres. Person boxes come from the 2D keypoints
in the sequence files; SMPL ground-truth orientation is rotated into the camera
frame with the per-frame extrinsics. 3DPW has no hand ground truth, and the hand
pathway does not change body joints, so it is not run here.

Data: ``<root>/sequenceFiles/test/*.pkl`` and ``<root>/imageFiles/<seq>/image_XXXXX.jpg``.
"""
import argparse
import glob
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from common import add_model_args, load_pipeline, normalize_rot6d, procrustes_align
from cadence.constants import SMPLX_TO_J14

KP_CONF_MIN, BOX_PAD = 0.1, 1.25


def person_box(p2d):
    x, y, c = p2d
    ok = c > KP_CONF_MIN
    if ok.sum() < 4:
        return None
    xs, ys = x[ok], y[ok]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * BOX_PAD
    return np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], np.float32)


def world_to_camera(orient_aa, cam_r):
    r = cam_r @ cv2.Rodrigues(orient_aa.astype(np.float64))[0]
    return cv2.Rodrigues(r)[0].flatten().astype(np.float32)


def j14(joints):
    j = joints[:, SMPLX_TO_J14]
    return j - j[:, -1:]                        # pelvis-relative


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--temporal", action="store_true", help="apply the temporal refiner per track")
    ap.add_argument("--max-seqs", type=int, default=0)
    add_model_args(ap, hands=False)
    args = ap.parse_args()
    pipe = load_pipeline(args, hands=False, temporal=args.temporal)
    from cadence.smplx_utils import smplx_forward
    dev = pipe.device

    pa_all, mpjpe_all, accel_all, n_all = [], [], [], []
    files = sorted(glob.glob(f"{args.root}/sequenceFiles/test/*.pkl"))[: args.max_seqs or None]
    for f in files:
        d = pickle.load(open(f, "rb"), encoding="latin1")
        seq, fids = str(d["sequence"]), np.asarray(d["img_frame_ids"])
        cams = np.asarray(d["cam_poses"], np.float32)
        for actor in range(len(d["poses"])):
            poses = np.asarray(d["poses"][actor], np.float32)
            betas = torch.from_numpy(np.asarray(d["betas"][actor], np.float32)[:10]).reshape(1, 10).to(dev)
            p2d, valid = np.asarray(d["poses2d"][actor], np.float32), np.asarray(d["campose_valid"][actor])
            zs, gts = [], []
            for t in range(len(poses)):
                if valid[t] < 0.5:
                    continue
                box = person_box(p2d[t])
                img = cv2.imread(f"{args.root}/imageFiles/{seq}/image_{int(fids[t]):05d}.jpg")
                if box is None or img is None:
                    continue
                zs.append(pipe.estimate_body(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), box)[0].cpu().numpy())
                go = torch.from_numpy(world_to_camera(poses[t, :3], cams[t, :3, :3])).reshape(1, 3).to(dev)
                gb = torch.from_numpy(poses[t, 3:66]).reshape(1, 63).to(dev)
                z45, z3 = torch.zeros(1, 45, device=dev), torch.zeros(1, 3, device=dev)
                gj, _ = smplx_forward(pipe.smplx, go, gb, z45, z45, z3, betas, torch.zeros(1, 10, device=dev))
                gts.append(gj[0].cpu().numpy())
            if len(zs) < 3:
                continue
            z = np.stack(zs)
            if args.temporal:
                z = pipe.refine_sequence(z)
            _, pj = pipe.mesh(normalize_rot6d(torch.from_numpy(z)).numpy())
            pred, gt = j14(pj), j14(np.stack(gts))
            pa_all.append(np.mean([np.linalg.norm(procrustes_align(p, g) - g, axis=-1).mean()
                                   for p, g in zip(pred, gt)]) * 1000)
            mpjpe_all.append(np.linalg.norm(pred - gt, axis=-1).mean() * 1000)
            acc = lambda x: x[2:] - 2 * x[1:-1] + x[:-2]
            accel_all.append(np.linalg.norm(acc(pred) - acc(gt), axis=-1).mean() * 1000)
            n_all.append(len(pred))
        print(f"  {Path(f).stem}: {len(pa_all)} tracks", flush=True)

    w = np.asarray(n_all, np.float64)
    print(f"\n3DPW test, {len(pa_all)} tracks ({'temporal' if args.temporal else 'per-frame'}), frame-weighted")
    print(f"  PA-MPJPE {np.average(pa_all, weights=w):.2f}  MPJPE {np.average(mpjpe_all, weights=w):.2f}  "
          f"Accel {np.average(accel_all, weights=w):.2f}")


if __name__ == "__main__":
    main()
