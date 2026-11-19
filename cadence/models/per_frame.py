"""Per-frame whole-body SMPL-X estimator (Sec. 3.1 of the paper).

Pipeline for one person crop (384 x 288):

1. A frozen C-RADIOv4 encoder yields features from blocks 8 (early), 17 (mid)
   and 26 (late), plus DINOv3 and SAM summary vectors. Each is projected to the
   decoder width D = 512. Body tokens read mid + late features; hand tokens also
   read separately projected early features, which keep finer spatial detail.
2. A 6-layer transformer decoder updates two token sets jointly:
   * 56 *query tokens* (camera, shape, orientation, 21 body joints, 2 x 15 hand
     joints, jaw, expression) that are regressed into SMPL-X parameters;
   * 55 *keypoint tokens* that carry where each joint currently is.
3. After every layer a head predicts SMPL-X parameters. Pose is accumulated as a
   residual over layers (coarse-to-fine); camera, shape and expression are
   predicted directly. The prediction is then fed back:
   * forward kinematics + weak-perspective projection give 3D/2D joints, which
     update the keypoint tokens (position embeddings + features sampled at the
     2D joints);
   * from layer 3 on, hand tokens attend to a 7x7 window of early features
     around each predicted wrist;
   * the prediction itself is encoded and added to the query tokens.
4. Dedicated final heads regress the output from the last query tokens.

Token layouts::

    queries   [0] cam  [1] shape  [2] orient  [3:24] body  [24:39] left hand
              [39:54] right hand  [54] jaw  [55] expression
    keypoints [0] pelvis  [1:22] body  [22:37] left hand  [37:52] right hand
              [52:55] jaw + eyes
"""
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import IDENTITY_ROT6D, DirectHead, PerJointRotationHead
from .radio import RADIOEncoder, feature_grid

# ---- token layout --------------------------------------------------------------
Q_CAM, Q_SHAPE, Q_ORIENT = 0, 1, 2
Q_BODY_START, Q_BODY_END = 3, 24
Q_LHAND_START, Q_LHAND_END = 24, 39
Q_RHAND_START, Q_RHAND_END = 39, 54
Q_JAW, Q_EXPR = 54, 55
N_QUERIES = 56

KP_LHAND_START, KP_LHAND_END = 22, 37
KP_RHAND_START, KP_RHAND_END = 37, 52
N_KEYPOINT_TOKENS = 55

HAND_QUERY_START, HAND_QUERY_END = Q_LHAND_START, Q_RHAND_END   # 30 hand queries
HAND_KP_START, HAND_KP_END = KP_LHAND_START, KP_RHAND_END       # 30 hand keypoint tokens

SMPLX_LWRIST, SMPLX_RWRIST = 20, 21

# Pose parameters are accumulated as residuals across decoder layers; camera,
# shape and expression are re-predicted directly at every layer.
RESIDUAL_KEYS = ("orient", "body_pose", "lhand_pose", "rhand_pose", "jaw_pose")


def build_2d_sincos_pos_embed(dim: int, grid_h: int, grid_w: int,
                              device=None, dtype=None) -> torch.Tensor:
    """Fixed 2D sine-cosine embedding ``[1, grid_h * grid_w, dim]`` (row-major)."""
    assert dim % 4 == 0
    device, dtype = device or torch.device("cpu"), dtype or torch.float32
    yy, xx = torch.meshgrid(torch.arange(grid_h, device=device, dtype=dtype),
                            torch.arange(grid_w, device=device, dtype=dtype), indexing="ij")
    q = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(q, device=device, dtype=dtype) / q))
    oy, ox = yy.reshape(-1)[:, None] * omega, xx.reshape(-1)[:, None] * omega
    pe = torch.cat([torch.sin(oy), torch.cos(oy), torch.sin(ox), torch.cos(ox)], dim=1)
    return pe.unsqueeze(0)


def weak_perspective_project(joints_rr: torch.Tensor, cam: torch.Tensor) -> torch.Tensor:
    """Root-relative joints ``[B, J, 3]`` + camera ``(tx, ty, s)`` -> crop NDC ``[B, J, 2]``."""
    s, tx, ty = cam[:, 2:3, None], cam[:, 0:1, None], cam[:, 1:2, None]
    return torch.cat([s * joints_rr[..., 0:1] + tx, s * joints_rr[..., 1:2] + ty], dim=-1)


# ---- encoder ---------------------------------------------------------------------

class MultiScaleRADIOExtractor(nn.Module):
    """RADIO features at three depths, projected to the decoder width.

    Body and hand tokens use separate projections of the same RADIO layers, so
    each pathway learns its own read-out.
    """

    def __init__(self, decoder_dim: int, early_layer: int, mid_layer: int, late_layer: int):
        super().__init__()
        self.layers = (early_layer, mid_layer, late_layer)
        self.radio = RADIOEncoder([early_layer, mid_layer, late_layer])
        c = self.radio.backbone_dim
        self.mid_proj = nn.Linear(c, decoder_dim)
        self.late_proj = nn.Linear(c, decoder_dim)
        self.dino_proj = nn.Linear(self.radio.dino_dim, decoder_dim)
        self.sam_proj = nn.Linear(self.radio.sam_dim, decoder_dim)
        self.hand_early_proj = nn.Linear(c, decoder_dim)
        self.hand_late_proj = nn.Linear(c, decoder_dim)
        # Set to True only when training LoRA adapters inside the backbone.
        self.backbone_grad = False

    @staticmethod
    def _proj_map(proj: nn.Linear, fmap: torch.Tensor) -> torch.Tensor:
        """Apply a linear projection channel-wise to a ``[B, C, H, W]`` map."""
        return proj(fmap.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.set_grad_enabled(self.backbone_grad and torch.is_grad_enabled()):
            out = self.radio(x)                    # frozen backbone (LoRA aside)
        early, mid, late = out["intermediates"]
        h, w = early.shape[2:]
        late_map = self._proj_map(self.late_proj, late)
        hand_early_map = self._proj_map(self.hand_early_proj, early)
        return {
            "mid_feat": self.mid_proj(mid.flatten(2).transpose(1, 2)),        # [B, N, D]
            "late_feat": late_map.flatten(2).transpose(1, 2),                 # [B, N, D]
            "dino_token": self.dino_proj(out["dino_summary"]),                # [B, D]
            "sam_token": self.sam_proj(out["sam_summary"]),                   # [B, D]
            "hand_early_feat": hand_early_map.flatten(2).transpose(1, 2),     # [B, N, D]
            "hand_early_spatial": hand_early_map,                             # [B, D, H, W]
            "hand_late_spatial": self._proj_map(self.hand_late_proj, late),   # [B, D, H, W]
            "late_spatial": late_map,                                         # [B, D, H, W]
            "feat_hw": (h, w),
        }


# ---- decoder building blocks ---------------------------------------------------------

class IntermediateHead(nn.Module):
    """Per-layer SMPL-X prediction (absolute at layer 0, residual afterwards)."""

    def __init__(self, d_model: int, hidden_dim: int = 256):
        super().__init__()
        self.orient_proj = nn.Linear(d_model, 6)
        self.jaw_proj = nn.Linear(d_model, 6)
        self.cam_proj = nn.Linear(d_model, 3)
        self.shape_proj = nn.Linear(2 * d_model, 10)
        self.expr_proj = nn.Linear(d_model, 10)
        self.body_rot_head = PerJointRotationHead(d_model, hidden_dim, n_joints=21)
        self.lhand_rot_head = PerJointRotationHead(d_model, hidden_dim, n_joints=15)
        self.rhand_rot_head = PerJointRotationHead(d_model, hidden_dim, n_joints=15)
        for m in (self.orient_proj, self.jaw_proj, self.cam_proj, self.shape_proj, self.expr_proj):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.orient_proj.bias.data.copy_(torch.tensor(IDENTITY_ROT6D))
        self.jaw_proj.bias.data.copy_(torch.tensor(IDENTITY_ROT6D))
        self.cam_proj.bias.data.copy_(torch.tensor([0.0, 0.0, 1.0]))

    def forward(self, q: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = q.shape[0]
        body_ctx = q[:, Q_BODY_START:Q_BODY_END].detach().mean(dim=1)
        return {
            "orient": self.orient_proj(q[:, Q_ORIENT]).reshape(b, 6),
            "body_pose": self.body_rot_head(q[:, Q_BODY_START:Q_BODY_END]).reshape(b, 126),
            "lhand_pose": self.lhand_rot_head(q[:, Q_LHAND_START:Q_LHAND_END]).reshape(b, 90),
            "rhand_pose": self.rhand_rot_head(q[:, Q_RHAND_START:Q_RHAND_END]).reshape(b, 90),
            "jaw_pose": self.jaw_proj(q[:, Q_JAW]).reshape(b, 6),
            "cam": self.cam_proj(q[:, Q_CAM]),
            "shape": self.shape_proj(torch.cat([q[:, Q_SHAPE], body_ctx], dim=-1)),
            "expression": self.expr_proj(q[:, Q_EXPR]),
        }


def _mlp(i: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d))


class PredictionFeedbackEncoder(nn.Module):
    """Encodes the current prediction into one vector per query token."""

    def __init__(self, d_model: int):
        super().__init__()
        self.rot_encoder = _mlp(6, d_model)      # every 6-D rotation
        self.cam_encoder = _mlp(3, d_model)
        self.scalar_encoder = _mlp(10, d_model)  # shape and expression
        for enc in (self.rot_encoder, self.cam_encoder, self.scalar_encoder):
            nn.init.zeros_(enc[-1].weight); nn.init.zeros_(enc[-1].bias)

    def forward(self, p: Dict[str, torch.Tensor]) -> torch.Tensor:
        b = p["orient"].shape[0]
        return torch.cat([
            self.cam_encoder(p["cam"]).unsqueeze(1),
            self.scalar_encoder(p["shape"]).unsqueeze(1),
            self.rot_encoder(p["orient"]).unsqueeze(1),
            self.rot_encoder(p["body_pose"].reshape(b, 21, 6)),
            self.rot_encoder(p["lhand_pose"].reshape(b, 15, 6)),
            self.rot_encoder(p["rhand_pose"].reshape(b, 15, 6)),
            self.rot_encoder(p["jaw_pose"]).unsqueeze(1),
            self.scalar_encoder(p["expression"]).unsqueeze(1),
        ], dim=1)                                 # [B, 56, D], same order as the queries


class DecoderLayer(nn.Module):
    """Self-attention over all tokens, cross-attention to mid+late features,
    an extra cross-attention from hand tokens to early features, then an FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1, self.dropout1 = nn.RMSNorm(d_model), nn.Dropout(dropout)
        self.cross_attn_late = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2, self.dropout2 = nn.RMSNorm(d_model), nn.Dropout(dropout)
        self.cross_attn_early = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_early, self.dropout_early = nn.RMSNorm(d_model), nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_dim, d_model), nn.Dropout(dropout))
        self.norm3 = nn.RMSNorm(d_model)

    def forward(self, queries, kp_tokens, body_memory, hand_memory):
        nq = queries.shape[1]
        x = torch.cat([queries, kp_tokens], dim=1)
        t = self.norm1(x)
        x = x + self.dropout1(self.self_attn(t, t, t)[0])
        t = self.norm2(x)
        x = x + self.dropout2(self.cross_attn_late(t, body_memory, body_memory)[0])

        # Hand query tokens and hand keypoint tokens read high-resolution early features.
        hq, hk = slice(HAND_QUERY_START, HAND_QUERY_END), slice(nq + HAND_KP_START, nq + HAND_KP_END)
        hand = torch.cat([x[:, hq], x[:, hk]], dim=1)
        h = self.norm_early(hand)
        hand = hand + self.dropout_early(self.cross_attn_early(h, hand_memory, hand_memory)[0])
        x = x.clone()
        n_hand_q = HAND_QUERY_END - HAND_QUERY_START
        x[:, hq], x[:, hk] = hand[:, :n_hand_q], hand[:, n_hand_q:]

        x = x + self.ffn(self.norm3(x))
        return x[:, :nq], x[:, nq:]


class KeypointPosEncoder(nn.Module):
    """2D or 3D joint position -> embedding."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.mlp = _mlp(input_dim, output_dim)

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        return self.mlp(p)


class KeypointTokenUpdater(nn.Module):
    """Gated update of keypoint tokens from the current joint estimate.

    The update is the sum of 3D and 2D position embeddings and features sampled
    at the projected 2D joints; joints projected outside the crop contribute nothing.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.pos_2d_encoder = KeypointPosEncoder(2, d_model)
        self.pos_3d_encoder = KeypointPosEncoder(3, d_model)
        self.feat_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(2 * d_model, d_model)
        nn.init.zeros_(self.gate_proj.weight)
        self.gate_proj.bias.data.fill_(3.0)       # sigmoid(3) ~ 0.95: near-additive start

    def forward(self, kp_tokens, joints_rr, joints_2d, spatial_feat, feat_hw):
        n = kp_tokens.shape[1]
        j3d, j2d = joints_rr[:, :n], joints_2d[:, :n]
        inside = ((j2d[..., 0].abs() < 1.0) & (j2d[..., 1].abs() < 1.0)).unsqueeze(-1).float()
        sampled = F.grid_sample(spatial_feat, j2d.unsqueeze(2), mode="bilinear",
                                padding_mode="zeros", align_corners=False).squeeze(3).permute(0, 2, 1)
        update = (self.pos_2d_encoder(j2d) + self.pos_3d_encoder(j3d)) * inside \
            + self.feat_proj(sampled) * inside
        gate = torch.sigmoid(self.gate_proj(torch.cat([kp_tokens, update], dim=-1)))
        return kp_tokens + gate * update


class WristROIAttention(nn.Module):
    """Hand tokens cross-attend to a ``roi x roi`` window of features at the wrist."""

    def __init__(self, d_model: int, roi_size: int, n_heads: int):
        super().__init__()
        self.roi_size = roi_size
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.1, batch_first=True)
        self.norm, self.dropout = nn.RMSNorm(d_model), nn.Dropout(0.1)
        self.wrist_pos_encoder = _mlp(2, d_model)

    def extract_roi(self, fmap: torch.Tensor, wrist_2d: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fmap.shape
        half = self.roi_size // 2
        offsets = torch.linspace(-half, half, self.roi_size, device=wrist_2d.device)
        gy, gx = torch.meshgrid(offsets / (h / 2), offsets / (w / 2), indexing="ij")
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1) \
            + wrist_2d.reshape(b, 1, 1, 2)
        roi = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return roi.flatten(2).permute(0, 2, 1)                        # [B, roi*roi, D]

    def forward(self, hand_tokens, fmap, wrist_2d):
        roi = self.extract_roi(fmap, wrist_2d)
        h = self.norm(hand_tokens + self.wrist_pos_encoder(wrist_2d).unsqueeze(1))
        return hand_tokens + self.dropout(self.cross_attn(h, roi, roi)[0])


# ---- model -------------------------------------------------------------------------------

class CadencePerFrame(nn.Module):
    """Per-frame whole-body SMPL-X estimator. See the module docstring."""

    def __init__(self, input_size: Tuple[int, int] = (384, 288), decoder_dim: int = 512,
                 decoder_heads: int = 8, decoder_layers: int = 6, decoder_ffn_dim: int = 2048,
                 dropout: float = 0.1, early_layer: int = 8, mid_layer: int = 17, late_layer: int = 26,
                 roi_size: int = 7, wrist_roi_start_layer: int = 3):
        super().__init__()
        self.decoder_dim = decoder_dim
        self.n_layers = decoder_layers
        self.wrist_roi_start_layer = wrist_roi_start_layer

        self.encoder = MultiScaleRADIOExtractor(decoder_dim, early_layer, mid_layer, late_layer)

        self.query_embed = nn.Parameter(torch.randn(1, N_QUERIES, decoder_dim) * 0.02)
        self.kp_embed = nn.Parameter(torch.randn(1, N_KEYPOINT_TOKENS, decoder_dim) * 0.02)
        # Position embedding of the mean pose's joints (filled from the checkpoint).
        self.register_buffer("mean_pose_kp_pe", torch.zeros(1, N_KEYPOINT_TOKENS, decoder_dim))

        self.layers = nn.ModuleList([DecoderLayer(decoder_dim, decoder_heads, decoder_ffn_dim, dropout)
                                     for _ in range(decoder_layers)])
        self.final_norm = nn.RMSNorm(decoder_dim)
        self.interm_heads = nn.ModuleList([IntermediateHead(decoder_dim) for _ in range(decoder_layers)])
        self.pred_feedback = PredictionFeedbackEncoder(decoder_dim)

        # CLIFF-style box conditioning, added to the camera and orientation queries.
        self.bbox_proj = nn.Sequential(nn.Linear(4, decoder_dim), nn.GELU(),
                                       nn.Linear(decoder_dim, decoder_dim))

        self.body_rot_head = PerJointRotationHead(decoder_dim, decoder_dim, n_joints=21)
        self.hand_rot_head = PerJointRotationHead(decoder_dim, decoder_dim, n_joints=15)
        self.orient_head = PerJointRotationHead(decoder_dim, decoder_dim)
        self.jaw_head = PerJointRotationHead(decoder_dim, decoder_dim)
        self.cam_head = DirectHead(decoder_dim, 3, default_bias=[0.0, 0.0, 1.0])
        self.shape_head = DirectHead(2 * decoder_dim, 10)   # shape query + pooled body queries
        self.expr_head = DirectHead(decoder_dim, 10)

        self.kp_updater = KeypointTokenUpdater(decoder_dim)        # all keypoint tokens
        self.hand_kp_updater = KeypointTokenUpdater(decoder_dim)   # hand tokens, hand features
        # Separate wrist-ROI attention for hand query tokens and hand keypoint tokens.
        self.wrist_roi_lhand = WristROIAttention(decoder_dim, roi_size, decoder_heads)
        self.wrist_roi_rhand = WristROIAttention(decoder_dim, roi_size, decoder_heads)
        self.wrist_roi_lhand_kp = WristROIAttention(decoder_dim, roi_size, decoder_heads)
        self.wrist_roi_rhand_kp = WristROIAttention(decoder_dim, roi_size, decoder_heads)

        # Learned 2D position embedding for feature tokens: fixed sin-cos plus a
        # gated learned residual, pe = sincos + tanh(alpha) * learned.
        gh, gw = feature_grid(input_size)
        self.register_buffer("spatial_pe_sincos", build_2d_sincos_pos_embed(decoder_dim, gh, gw))
        self.spatial_pe_learned = nn.Parameter(torch.zeros(1, gh * gw, decoder_dim))
        self.spatial_pe_alpha = nn.Parameter(torch.tensor(0.0))

    # ---------------------------------------------------------------------------------
    def _final_heads(self, q: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = q.shape[0]
        return {
            "cam": self.cam_head(q[:, Q_CAM]),
            "shape": self.shape_head(torch.cat([q[:, Q_SHAPE], q[:, Q_BODY_START:Q_BODY_END].mean(1)], -1)),
            "orient": self.orient_head(q[:, Q_ORIENT:Q_ORIENT + 1]).reshape(b, 6),
            "body_pose": self.body_rot_head(q[:, Q_BODY_START:Q_BODY_END]).reshape(b, 126),
            "lhand_pose": self.hand_rot_head(q[:, Q_LHAND_START:Q_LHAND_END]).reshape(b, 90),
            "rhand_pose": self.hand_rot_head(q[:, Q_RHAND_START:Q_RHAND_END]).reshape(b, 90),
            "jaw_pose": self.jaw_head(q[:, Q_JAW:Q_JAW + 1]).reshape(b, 6),
            "expression": self.expr_head(q[:, Q_EXPR]),
        }

    def _feedback(self, queries, kp_tokens, pred, fk_fn, enc, layer_idx):
        """Feed the layer's prediction back into both token sets."""
        joints_rr = fk_fn(pred)["joints_root_rel"]
        joints_2d = weak_perspective_project(joints_rr, pred["cam"])
        feat_hw = enc["feat_hw"]

        kp_tokens = self.kp_updater(kp_tokens, joints_rr, joints_2d, enc["late_spatial"], feat_hw)
        hs = slice(HAND_KP_START, HAND_KP_END)
        hand_kp = self.hand_kp_updater(kp_tokens[:, hs], joints_rr[:, hs], joints_2d[:, hs],
                                       enc["hand_late_spatial"], feat_hw)
        kp_tokens = kp_tokens.clone()
        kp_tokens[:, hs] = hand_kp

        if layer_idx >= self.wrist_roi_start_layer:
            fmap = enc["hand_early_spatial"]
            lw, rw = joints_2d[:, SMPLX_LWRIST], joints_2d[:, SMPLX_RWRIST]
            lq, rq = slice(Q_LHAND_START, Q_LHAND_END), slice(Q_RHAND_START, Q_RHAND_END)
            queries = queries.clone()
            queries[:, lq] = self.wrist_roi_lhand(queries[:, lq], fmap, lw)
            queries[:, rq] = self.wrist_roi_rhand(queries[:, rq], fmap, rw)
            lk, rk = slice(KP_LHAND_START, KP_LHAND_END), slice(KP_RHAND_START, KP_RHAND_END)
            kp_tokens = kp_tokens.clone()
            kp_tokens[:, lk] = self.wrist_roi_lhand_kp(kp_tokens[:, lk], fmap, lw)
            kp_tokens[:, rk] = self.wrist_roi_rhand_kp(kp_tokens[:, rk], fmap, rw)

        queries = queries + self.pred_feedback({k: v.detach() for k, v in pred.items()})
        return queries, kp_tokens

    def forward(self, images: torch.Tensor, fk_fn: Optional[Callable] = None,
                bbox_info: Optional[torch.Tensor] = None,
                return_features: bool = False) -> Dict[str, torch.Tensor]:
        """Estimate SMPL-X for a batch of crops.

        Args:
            images: ``[B, 3, 384, 288]`` RGB crops in ``[0, 1]``.
            fk_fn: callable mapping a prediction dict to pelvis-relative joints
                (``smplx_utils.make_decoder_fk``). Without it the keypoint feedback
                is skipped, which is *not* how the model was trained.
            bbox_info: ``[B, 4]`` CLIFF conditioning from ``crops.bbox_info``.
            return_features: also return encoder features and final query tokens.

        Returns:
            dict with 6-D rotations ``orient (B,6)``, ``body_pose (B,126)``,
            ``lhand_pose``/``rhand_pose (B,90)``, ``jaw_pose (B,6)`` and
            ``shape (B,10)``, ``expression (B,10)``, ``cam (B,3)``.
        """
        b = images.shape[0]
        enc = self.encoder(images)
        h, w = enc["feat_hw"]

        # Decoder memories: [dino, sam] summary tokens + position-embedded features.
        global_tokens = torch.stack([enc["dino_token"], enc["sam_token"]], dim=1)
        body_memory = torch.cat([global_tokens, enc["mid_feat"], enc["late_feat"]], dim=1)
        hand_memory = torch.cat([global_tokens, enc["hand_early_feat"]], dim=1)
        dtype = body_memory.dtype
        pe = self.spatial_pe_sincos.to(dtype) + torch.tanh(self.spatial_pe_alpha).to(dtype) \
            * self.spatial_pe_learned.to(dtype)
        n = h * w
        body_memory = body_memory.clone()
        body_memory[:, 2:2 + n] += pe            # mid features
        body_memory[:, 2 + n:2 + 2 * n] += pe    # late features
        hand_memory = hand_memory.clone()
        hand_memory[:, 2:] += pe

        queries = self.query_embed.expand(b, -1, -1)
        kp_tokens = self.kp_embed.expand(b, -1, -1) + self.mean_pose_kp_pe
        if bbox_info is not None:
            box = self.bbox_proj(bbox_info.to(queries.dtype))
            queries = queries.clone()
            queries[:, Q_CAM] = queries[:, Q_CAM] + box
            queries[:, Q_ORIENT] = queries[:, Q_ORIENT] + box

        pred = None
        for i, layer in enumerate(self.layers):
            queries, kp_tokens = layer(queries, kp_tokens, body_memory, hand_memory)
            step = self.interm_heads[i](queries)
            if pred is None:
                pred = step                                             # layer 0: absolute
            else:
                pred = {k: pred[k] + step[k] if k in RESIDUAL_KEYS else step[k] for k in step}
            if fk_fn is not None and i < self.n_layers - 1:
                queries, kp_tokens = self._feedback(queries, kp_tokens, pred, fk_fn, enc, i)

        final_queries = self.final_norm(queries)
        out = self._final_heads(final_queries)
        if return_features:
            out["features"] = {"late_spatial": enc["late_spatial"], "final_queries": final_queries}
        return out

    @staticmethod
    def to_z(p: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Pack a prediction dict into the 341-d layout (``constants`` docstring)."""
        return torch.cat([p["body_pose"], p["lhand_pose"], p["rhand_pose"], p["jaw_pose"],
                          p["expression"], p["orient"], p["shape"], p["cam"]], -1)
