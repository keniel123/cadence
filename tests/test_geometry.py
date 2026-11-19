"""CPU-only tests for geometry and cropping (no weights needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence import constants as C  # noqa: E402
from cadence.crops import (bbox_info, crop_and_resize, hand_box_from_joints,  # noqa: E402
                           image_points_to_crop, project_to_image)
from cadence.geometry import normalize_rot6d, procrustes_align, rot6d_to_axis_angle, rot6d_to_rotmat  # noqa: E402
from cadence.models.temporal_refiner import gather_rot, scatter_rot  # noqa: E402


def test_identity_rot6d():
    ident = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    assert torch.allclose(rot6d_to_rotmat(ident)[0], torch.eye(3), atol=1e-6)
    assert torch.allclose(rot6d_to_axis_angle(ident), torch.zeros(1, 3), atol=1e-6)


def test_axis_angle_roundtrip():
    aa = torch.tensor([[0.3, -0.2, 0.5]])
    r = torch.from_numpy(__import__("cv2").Rodrigues(aa[0].double().numpy())[0]).float()
    six = r[:, :2].reshape(1, 6)                     # row-major first two columns
    assert torch.allclose(rot6d_to_axis_angle(six), aa, atol=1e-4)


def test_normalize_rot6d_is_orthonormal():
    z = torch.randn(4, C.Z_DIM)
    r = rot6d_to_rotmat(normalize_rot6d(z)[:, C.BODY].reshape(-1, 6))
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3).expand_as(r), atol=1e-5)


def test_gather_scatter_roundtrip():
    z = torch.randn(2, 5, C.Z_DIM)
    assert torch.equal(scatter_rot(z, gather_rot(z)), z)


def test_procrustes_recovers_similarity():
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(30, 3))
    r = __import__("cv2").Rodrigues(np.array([0.4, -0.1, 0.7]))[0]
    pred = 1.7 * gt @ r.T + np.array([0.3, -2.0, 1.0])
    assert np.allclose(procrustes_align(pred, gt), gt, atol=1e-8)


def test_crop_shape_and_padding():
    img = np.full((100, 200, 3), 255, np.uint8)
    crop = crop_and_resize(img, (-50, -50, 50, 50))  # partly outside the image
    assert crop.shape == (C.INPUT_H, C.INPUT_W, 3)
    assert crop[0, 0].sum() == 0                     # zero padding outside


def test_bbox_info_centre_ray():
    info = bbox_info((90, 40, 110, 60), img_h=100, img_w=200)
    assert np.allclose(info[:3], [0, 0, 1], atol=1e-6)


def test_project_and_crop_coordinates_agree():
    box = np.array([100, 50, 300, 450], np.float32)
    pts = project_to_image(np.zeros((1, 3)), np.array([0.0, 0.0, 1.0]), box)
    assert np.allclose(pts[0], [(100 + 300) / 2, (50 + 450) / 2], atol=1e-4)   # crop centre
    hb = hand_box_from_joints(np.array([[10.0, 10.0], [30.0, 40.0]]))
    uv = image_points_to_crop(np.array([[(hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2]]), hb)
    assert np.allclose(uv, 0.5, atol=1e-6)


def test_hand_box_rejects_bad_padding():
    with pytest.raises(ValueError):
        hand_box_from_joints(np.zeros((2, 2)), pad=0.5)
