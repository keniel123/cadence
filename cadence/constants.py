"""Shared constants: input geometry and the packed 341-d SMPL-X parameter layout.

Every stage of CADENCE exchanges one flat vector per frame, ``z`` of size 341.
Rotations use the continuous 6-D representation of Zhou et al. (CVPR 2019),
stored row-major as the first two columns of the 3x3 rotation matrix.

    z[  0:126]  body pose        21 joints x 6
    z[126:216]  left-hand pose   15 joints x 6
    z[216:306]  right-hand pose  15 joints x 6
    z[306:312]  jaw              1 joint   x 6
    z[312:322]  expression       10 coefficients
    z[322:328]  global orient    1 joint   x 6
    z[328:338]  shape (betas)    10 coefficients
    z[338:341]  camera           weak perspective (tx, ty, s)
"""

# Network input: person crops are resized to (H, W) = (384, 288).
INPUT_H, INPUT_W = 384, 288
INPUT_SIZE = (INPUT_H, INPUT_W)

# Person and hand boxes are expanded by this factor before cropping. The released
# weights were trained with this margin, so it must not change.
BBOX_EXPAND_RATIO = 1.2

# Hand crops are resized to this square resolution before encoding.
HAND_CROP_SIZE = 256

# Default padding around projected hand joints before the 1.2x crop margin
# (effective hand field of view = 1.6 x 1.2 = 1.92x the tight joint extent).
DEFAULT_HAND_BOX_PADDING = 1.6

# ---- 341-d layout -----------------------------------------------------------
Z_DIM = 341
BODY = slice(0, 126)
LHAND = slice(126, 216)
RHAND = slice(216, 306)
JAW = slice(306, 312)
EXPR = slice(312, 322)
ORIENT = slice(322, 328)
SHAPE = slice(328, 338)
CAM = slice(338, 341)

# Slices holding 6-D rotations (re-orthonormalised after any edit).
ROTATION_SLICES = {"body": BODY, "lhand": LHAND, "rhand": RHAND, "jaw": JAW, "orient": ORIENT}

# ---- SMPL-X joint indices (output of the SMPL-X layer) ------------------------
SMPLX_PELVIS = 0
SMPLX_LWRIST, SMPLX_RWRIST = 20, 21
SMPLX_LHAND_JOINTS = list(range(25, 40))   # 15 left-hand joints
SMPLX_RHAND_JOINTS = list(range(40, 55))   # 15 right-hand joints

# 14-joint LSP subset used by the 3DPW / EHF body protocol (pelvis last).
SMPLX_TO_J14 = [1, 2, 4, 5, 7, 8, 12, 16, 17, 18, 19, 20, 21, 0]
