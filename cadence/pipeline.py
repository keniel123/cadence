"""End-to-end CADENCE inference.

    from cadence import CadencePipeline
    pipe = CadencePipeline.from_pretrained("weights", smplx_dir="body_models")
    z = pipe.estimate_frame(rgb, person_box)          # (341,) per-frame + hand pathway
    z_seq = pipe.refine_sequence(np.stack(zs))         # (T, 341) temporal refiner

See ``constants.py`` for the 341-d parameter layout.
"""
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from . import constants as C
from .crops import bbox_info, crop_and_resize, hand_box_from_joints, project_to_image
from .models.hand_pathway import HandPathway
from .models.lora import apply_lora_to_radio, set_lora_enabled
from .models.per_frame import CadencePerFrame
from .models.radio import merge_backbone_adaptation
from .models.temporal_refiner import TemporalRefiner, TemporalRefinerConfig, refine_sequence
from .smplx_utils import fk_from_z, make_decoder_fk, make_smplx_layer

PER_FRAME_FILE = "cadence_per_frame.pt"
HAND_FILE = "hand_pathway.pt"
TEMPORAL_FILE = "temporal_refiner.pt"
MEDIAPIPE_HAND_FILE = "hand_landmarker.task"


def _to_tensor(img: np.ndarray, device) -> torch.Tensor:
    """HWC uint8/float image -> [1, 3, H, W] float in [0, 1]."""
    x = img.astype(np.float32)
    if img.dtype == np.uint8:
        x /= 255.0
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)


class CadencePipeline:
    """Per-frame estimator + hand pathway + temporal refiner.

    Any stage can be disabled at load time. All methods take RGB ``uint8`` images
    and boxes ``(x1, y1, x2, y2)`` in original-image pixels.
    """

    def __init__(self, per_frame: CadencePerFrame, smplx_layer, device,
                 hand_pathway: Optional[HandPathway] = None, hand_keypoints=None,
                 temporal: Optional[TemporalRefiner] = None,
                 hand_box_padding: float = C.DEFAULT_HAND_BOX_PADDING):
        self.model, self.smplx, self.device = per_frame, smplx_layer, device
        self.fk_fn = make_decoder_fk(smplx_layer)
        self.hand_pathway, self.hand_keypoints = hand_pathway, hand_keypoints
        self.temporal = temporal
        self.hand_box_padding = hand_box_padding

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, weights_dir="weights", smplx_dir="body_models", device="cuda",
                        hand: bool = True, temporal: bool = True,
                        hand_keypoints: str = "vitpose",
                        hand_box_padding: float = C.DEFAULT_HAND_BOX_PADDING) -> "CadencePipeline":
        """Load released weights (see ``scripts/download_weights.py``).

        ``hand_keypoints`` selects the 2D hand keypoint source for the hand
        pathway: ``"vitpose"`` (benchmark setting) or ``"mediapipe"``.
        """
        weights_dir, device = Path(weights_dir), torch.device(device)
        ckpt = torch.load(weights_dir / PER_FRAME_FILE, map_location="cpu", weights_only=False)
        model = CadencePerFrame(**ckpt["config"])
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        bad = [k for k in missing if not k.startswith("encoder.radio.")]
        if bad or unexpected:
            raise RuntimeError(f"per-frame weights mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
        # Public RADIO weights + CADENCE's low-rank backbone adaptation.
        merge_backbone_adaptation(model.encoder.radio, ckpt["backbone_adaptation"])
        model = model.eval().to(device)

        hand_net = kp_source = None
        if hand:
            hk = torch.load(weights_dir / HAND_FILE, map_location="cpu", weights_only=False)
            hand_net = HandPathway(dim=model.decoder_dim, layers=hk["layers"])
            hand_net.load_state_dict(hk["state_dict"])
            hand_net = hand_net.eval().to(device)
            # The hand pathway owns a LoRA on the shared backbone, enabled only for hand crops.
            radio = model.encoder.radio
            apply_lora_to_radio(radio, rank=hk["lora_rank"], alpha=hk["lora_alpha"])
            _, unexpected = radio.load_state_dict(hk["lora"], strict=False)
            if unexpected:
                raise RuntimeError(f"hand LoRA keys not found in backbone: {unexpected[:5]}")
            set_lora_enabled(radio, False)
            if hand_keypoints == "vitpose":
                from .keypoints import ViTPoseHands
                kp_source = ViTPoseHands(device=str(device))
            elif hand_keypoints == "mediapipe":
                from .keypoints import MediaPipeHands
                kp_source = MediaPipeHands(str(weights_dir / MEDIAPIPE_HAND_FILE))
            else:
                raise ValueError(f"unknown hand keypoint source: {hand_keypoints}")

        refiner = None
        if temporal:
            tk = torch.load(weights_dir / TEMPORAL_FILE, map_location="cpu", weights_only=False)
            refiner = TemporalRefiner(TemporalRefinerConfig(**tk["config"]))
            refiner.load_state_dict(tk["state_dict"])
            refiner = refiner.eval().to(device)

        layer = make_smplx_layer(smplx_dir, device)
        return cls(model, layer, device, hand_net, kp_source, refiner, hand_box_padding)

    # ------------------------------------------------------------------ stage 1
    @torch.no_grad()
    def estimate_body(self, rgb: np.ndarray, person_box,
                      focal=None, princpt=None) -> torch.Tensor:
        """Per-frame whole-body estimate. Returns ``(1, 341)`` (6-D rotations)."""
        h, w = rgb.shape[:2]
        crop = crop_and_resize(rgb, person_box).astype(np.float32) / 255.0
        info = torch.from_numpy(bbox_info(person_box, h, w, focal, princpt)).unsqueeze(0).to(self.device)
        if self.hand_pathway is not None:
            set_lora_enabled(self.model.encoder.radio, False)   # body crop: plain backbone
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            p = self.model(_to_tensor(crop, self.device), fk_fn=self.fk_fn, bbox_info=info)
        return CadencePerFrame.to_z(p).float()

    # ------------------------------------------------------------------ stage 2
    @torch.no_grad()
    def hand_boxes(self, z: torch.Tensor, person_box) -> Tuple[np.ndarray, np.ndarray]:
        """Hand boxes from the projected hand joints of a per-frame estimate."""
        joints, _ = fk_from_z(self.smplx, z)
        j = joints[0].cpu().numpy()
        cam = z[0, C.CAM].cpu().numpy()
        return tuple(hand_box_from_joints(project_to_image(j[idx], cam, person_box), self.hand_box_padding)
                     for idx in (C.SMPLX_LHAND_JOINTS, C.SMPLX_RHAND_JOINTS))

    @torch.no_grad()
    def _encode_hand(self, rgb: np.ndarray, box) -> torch.Tensor:
        """Encode one hand crop with the shared backbone + hand LoRA -> ``[1, D, H, W]``."""
        crop = crop_and_resize(rgb, box, (C.HAND_CROP_SIZE, C.HAND_CROP_SIZE)).astype(np.float32) / 255.0
        x = F.interpolate(_to_tensor(crop, self.device), size=C.INPUT_SIZE, mode="bilinear", align_corners=False)
        set_lora_enabled(self.model.encoder.radio, True)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                feat = self.model.encoder(x)["late_spatial"].float()
        finally:
            set_lora_enabled(self.model.encoder.radio, False)
        return feat

    @torch.no_grad()
    def refine_hands(self, rgb: np.ndarray, person_box, z: torch.Tensor,
                     hand_boxes: Optional[Sequence] = None) -> torch.Tensor:
        """Replace the finger rotations of ``z`` with the hand pathway's prediction.

        ``hand_boxes`` = (left, right) boxes; by default they come from the
        projected hand joints of ``z``. A hand without keypoints keeps its
        per-frame fingers.
        """
        if self.hand_pathway is None:
            return z
        lbox, rbox = hand_boxes if hand_boxes is not None else self.hand_boxes(z, person_box)
        lkp, rkp = self.hand_keypoints(rgb, person_box, lbox, rbox)
        z = z.clone()
        for side, (box, kp, sl) in enumerate(((lbox, lkp, C.LHAND), (rbox, rkp, C.RHAND))):
            if box is None or kp is None:
                continue
            feat = self._encode_hand(rgb, box)
            kp_t = torch.from_numpy(kp).unsqueeze(0).to(self.device).clamp(0, 1)
            z[:, sl] = self.hand_pathway(feat, kp_t, side=side)
        return z

    def estimate_frame(self, rgb: np.ndarray, person_box, **kw) -> np.ndarray:
        """Per-frame estimate followed by the hand pathway. Returns ``(341,)``."""
        z = self.estimate_body(rgb, person_box, **kw)
        z = self.refine_hands(rgb, person_box, z)
        return z[0].cpu().numpy()

    # ------------------------------------------------------------------ stage 3
    @torch.no_grad()
    def refine_sequence(self, z_seq: np.ndarray) -> np.ndarray:
        """Temporal refinement of a ``(T, 341)`` clip. Camera is passed through."""
        if self.temporal is None:
            return z_seq
        z = torch.from_numpy(np.asarray(z_seq, np.float32)).to(self.device)
        out = refine_sequence(self.temporal, z).cpu().numpy()
        out[:, C.CAM] = z_seq[:, C.CAM]
        return out

    # ------------------------------------------------------------------ geometry
    @torch.no_grad()
    def mesh(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(T, 341)`` -> pelvis-relative ``(vertices (T,V,3), joints (T,J,3))`` in metres."""
        zt = torch.from_numpy(np.asarray(z, np.float32)).reshape(-1, C.Z_DIM).to(self.device)
        joints, verts = fk_from_z(self.smplx, zt)
        return verts.cpu().numpy(), joints.cpu().numpy()

    @property
    def faces(self) -> np.ndarray:
        return self.smplx.faces.astype(np.int32)
