"""High-resolution hand pathway (Sec. 3.2 of the paper).

Each hand is cropped from the original image, encoded by the shared RADIO
backbone (with a hand-only LoRA), and its features are bilinearly sampled at the
21 2D hand keypoints. Fifteen learned finger queries cross-attend to these
keypoint tokens and regress the 15 finger rotations of that hand directly.

The prediction replaces only the finger rotations in the whole-body estimate;
wrist, body, face, shape and camera are untouched, so body accuracy is identical
with or without the pathway.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_HAND_KEYPOINTS = 21      # wrist + 4 per finger, thumb -> pinky (MediaPipe/COCO order)
N_FINGER_JOINTS = 15


class XBlock(nn.Module):
    """Pre-norm block: self-attention over queries, cross-attention to memory, FFN."""

    def __init__(self, dim: int, heads: int = 8, ffn: int = 2048):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2, self.kvn = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_pe: torch.Tensor) -> torch.Tensor:
        h = self.n1(q)
        q = q + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.n2(q)
        kvn = self.kvn(kv)
        q = q + self.cross(h, kvn + kv_pe, kvn, need_weights=False)[0]
        return q + self.ffn(self.n3(q))


class HandPathway(nn.Module):
    """Hand crop features + 21 keypoints -> finger pose ``(B, 90)`` (15 x 6-D)."""

    def __init__(self, dim: int = 512, layers: int = 4, heads: int = 8, ffn: int = 2048):
        super().__init__()
        self.feat_proj = nn.Linear(dim, dim)
        self.kp_pe = nn.Parameter(torch.zeros(1, N_HAND_KEYPOINTS, dim))   # keypoint identity
        self.side = nn.Parameter(torch.zeros(2, 1, dim))                    # left / right
        self.canon_q = nn.Parameter(torch.zeros(N_FINGER_JOINTS, dim))      # finger queries
        self.blocks = nn.ModuleList([XBlock(dim, heads, ffn) for _ in range(layers)])
        self.h_abs = nn.Linear(dim, 6)
        # Output = flat-hand identity + learned offset.
        self.register_buffer("canon_base", torch.tensor([1., 0., 0., 1., 0., 0.]).repeat(N_FINGER_JOINTS))
        nn.init.trunc_normal_(self.kp_pe, std=0.02)
        nn.init.trunc_normal_(self.canon_q, std=0.02)
        nn.init.zeros_(self.h_abs.weight); nn.init.zeros_(self.h_abs.bias)

    @staticmethod
    def sample_at_keypoints(feat: torch.Tensor, kp: torch.Tensor) -> torch.Tensor:
        """``feat (B,C,H,W)``, ``kp (B,21,2)`` in [0, 1] crop coords -> ``(B,21,C)``."""
        grid = (kp * 2 - 1).unsqueeze(1)
        return F.grid_sample(feat, grid, mode="bilinear", align_corners=False).squeeze(2).transpose(1, 2)

    def forward(self, feat: torch.Tensor, kp: torch.Tensor, side: int) -> torch.Tensor:
        """``side`` is 0 for the left hand and 1 for the right hand."""
        b = feat.shape[0]
        tokens = self.feat_proj(self.sample_at_keypoints(feat, kp)) + self.kp_pe + self.side[side]
        q = self.canon_q.unsqueeze(0).expand(b, -1, -1)
        zero_pe = torch.zeros_like(tokens)
        for blk in self.blocks:
            q = blk(q, tokens, zero_pe)
        return self.canon_base + self.h_abs(q).reshape(b, -1)
