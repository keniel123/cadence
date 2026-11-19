"""Kinematic-aware, content-adaptive multi-rate temporal refiner (Sec. 3.3 of the paper).

Input: a clip of packed per-frame parameters ``(B, T, 341)``. The refiner works
on the 53 joint rotations (global orientation, 21 body joints, jaw, 2 x 15 hand
joints); shape, expression and camera pass through unchanged. It uses pose only,
with no image input.

1. Each rotation is embedded together with its frame-to-frame velocity and
   acceleration, a joint identity and a time embedding.
2. A transformer attends over time for every joint, then over joints within each
   frame, masked to SMPL-X kinematic-tree neighbours up to two hops away
   (*kinematic-tree attention*), so a wrist sees its forearm and fingers.
3. A bank of four learned, symmetric (zero-phase) FIR kernels is applied to every
   joint's rotation track. The kernels start as identity and Gaussians of
   sigma = 1, 2 and 4 frames.
4. For every joint and every frame, a selector predicts softmax weights over the
   four filtered tracks, conditioned on the transformer features and a clip-level
   motion context (*multi-rate*: each joint chooses its own bandwidth, and can
   change it over time). Its prior starts body and global orientation on the
   sigma = 2 kernel and the jaw, hands and forearms on the identity kernel, so fast
   hand strokes pass through unless the model has learned to smooth them.

Every kernel is a convex, symmetric low-pass filter, so any mixture of them is
too: the output never lags and never has more jitter than the input.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import normalize_rot6d

# SMPL-X parents of the first 55 joints.
PARENTS_55 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18,
              19, 15, 15, 15, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37,
              38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53]
JOINTS = list(range(0, 23)) + list(range(25, 55))   # 53 rotation joints (eyes skipped)
JIDX = {j: i for i, j in enumerate(JOINTS)}
NJ = len(JOINTS)

# Groups in the 53-joint index space.
JAW = slice(22, 23)
HANDS = slice(23, 53)
FOREARMS = [18, 19, 20, 21]                         # elbows and wrists

# Kernel bank slots, ordered by smoothing strength (sigma in frames).
IDENTITY, LIGHT, MEDIUM, HEAVY = 0, 1, 2, 3
BANK_SIGMAS = (0.0, 1.0, 2.0, 4.0)


def _slot(j: int) -> int:
    """Start of SMPL-X joint ``j``'s 6-D rotation inside the 341-d vector."""
    if j == 0:
        return 322                    # global orientation
    if 1 <= j <= 21:
        return (j - 1) * 6            # body
    if j == 22:
        return 306                    # jaw
    if 25 <= j <= 39:
        return 126 + (j - 25) * 6     # left hand
    return 216 + (j - 40) * 6         # right hand


SLOT = [_slot(j) for j in JOINTS]


def _tree_block_mask() -> torch.Tensor:
    """Attention mask over the 53 joints: True where attention is blocked.

    A joint may attend to itself and to kinematic-tree neighbours up to two hops away.
    """
    adj = torch.eye(NJ)
    for j in JOINTS:
        p = PARENTS_55[j]
        if p in JIDX:
            adj[JIDX[j], JIDX[p]] = adj[JIDX[p], JIDX[j]] = 1.0
    return ~((adj @ adj + adj) > 0.5)


def gather_rot(z: torch.Tensor) -> torch.Tensor:
    """``(B, T, 341)`` -> ``(B, T, 53, 6)`` joint rotations."""
    idx = torch.tensor([s + k for s in SLOT for k in range(6)], device=z.device)
    return z[..., idx].reshape(*z.shape[:2], NJ, 6)


def scatter_rot(z: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Write ``(B, T, 53, 6)`` rotations back into a copy of ``(B, T, 341)``."""
    out = z.clone()
    for i, s in enumerate(SLOT):
        out[..., s:s + 6] = rot[..., i, :]
    return out


def _orthonormalize(rot: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt on ``(..., 6)`` rotations."""
    x = rot.reshape(*rot.shape[:-1], 3, 2)
    b1 = F.normalize(x[..., 0], dim=-1, eps=1e-6)
    a2 = x[..., 1]
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-6)
    return torch.stack([b1, b2], dim=-1).reshape(*rot.shape)


def _zero_linear(i: int, o: int) -> nn.Linear:
    lin = nn.Linear(i, o)
    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
    return lin


class SymmetricKernelBank(nn.Module):
    """Learned zero-phase FIR kernels, applied to every rotation track.

    Only the centre and one side of each kernel are stored and mirrored, which
    makes the kernel symmetric (no temporal lag); a softmax over the full kernel
    keeps the taps non-negative and summing to one.
    """

    def __init__(self, k: int = 9, n_filters: int = 4, sigmas=BANK_SIGMAS):
        super().__init__()
        assert k % 2 == 1, "kernel size must be odd"
        self.k, self.n_filters = k, n_filters
        dist = torch.arange(k // 2 + 1, dtype=torch.float32)
        half = torch.empty(n_filters, k // 2 + 1)
        for f in range(n_filters):
            sigma = sigmas[min(f, len(sigmas) - 1)]
            if sigma <= 0:
                half[f] = -8.0; half[f, 0] = 8.0          # ~delta: identity
            else:
                half[f] = -0.5 * (dist / sigma) ** 2      # ~Gaussian(sigma)
        self.half_logits = nn.Parameter(half)

    def kernels(self) -> torch.Tensor:
        """``(n_filters, k)`` normalised symmetric kernels."""
        centre, side = self.half_logits[:, :1], self.half_logits[:, 1:]
        return torch.softmax(torch.cat([side.flip(-1), centre, side], dim=-1), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, J, C)`` -> ``(B, T, J, C, n_filters)``, edges replicate-padded."""
        b, t, j, c = x.shape
        sig = F.pad(x.permute(0, 2, 3, 1).reshape(b * j * c, 1, t), (self.k // 2,) * 2, mode="replicate")
        out = F.conv1d(sig, self.kernels().unsqueeze(1)).reshape(b, j, c, self.n_filters, t)
        return out.permute(0, 4, 1, 2, 3).contiguous()


@dataclass
class TemporalRefinerConfig:
    d: int = 192              # token width
    t_layers: int = 2         # temporal attention layers
    tree_layers: int = 2      # kinematic-tree attention layers
    heads: int = 4
    max_t: int = 64           # longest window supported by the time embedding
    k: int = 9                # FIR kernel length (frames)
    n_filters: int = 4        # kernels in the bank
    use_tree: bool = True
    use_motion_ctx: bool = True
    sel_bias_init: float = 4.0


class TemporalRefiner(nn.Module):
    def __init__(self, cfg: TemporalRefinerConfig = TemporalRefinerConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.rot_embed = nn.Linear(6, d)
        self.dyn_embed = nn.Linear(12, d)                       # velocity (6) + acceleration (6)
        self.joint_emb = nn.Parameter(torch.randn(1, 1, NJ, d) * 0.02)
        self.tpos = nn.Parameter(torch.zeros(1, cfg.max_t, 1, d))
        layer = lambda: nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, dropout=0.1, batch_first=True,
                                                   norm_first=True, activation="gelu")
        self.temporal = nn.TransformerEncoder(layer(), cfg.t_layers, enable_nested_tensor=False)
        if cfg.use_tree:
            self.tree = nn.TransformerEncoder(layer(), cfg.tree_layers, enable_nested_tensor=False)
            self.register_buffer("tree_mask", _tree_block_mask())
        if cfg.use_motion_ctx:
            self.ctx_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), _zero_linear(d, d))
        self.bank = SymmetricKernelBank(cfg.k, cfg.n_filters)
        self.sel_head = _zero_linear(d, cfg.n_filters)
        self.sel_joint_bias = nn.Parameter(self._selector_prior())

    def _selector_prior(self) -> torch.Tensor:
        """Per-joint prior: medium kernel for body/orientation, identity for jaw, hands, forearms."""
        choice = torch.full((NJ,), MEDIUM, dtype=torch.long)
        choice[JAW] = IDENTITY
        choice[HANDS] = IDENTITY
        choice[FOREARMS] = IDENTITY
        bias = torch.zeros(NJ, self.cfg.n_filters)
        bias[torch.arange(NJ), choice] = self.cfg.sel_bias_init
        return bias

    def _features(self, rot: torch.Tensor) -> torch.Tensor:
        b, t = rot.shape[:2]
        vel, acc = torch.zeros_like(rot), torch.zeros_like(rot)
        vel[:, 1:] = rot[:, 1:] - rot[:, :-1]
        acc[:, 1:-1] = rot[:, 2:] - 2 * rot[:, 1:-1] + rot[:, :-2]
        h = self.rot_embed(rot) + self.joint_emb + self.tpos[:, :t] + self.dyn_embed(torch.cat([vel, acc], -1))
        h = self.temporal(h.permute(0, 2, 1, 3).reshape(b * NJ, t, -1))       # over time, per joint
        h = h.reshape(b, NJ, t, -1).permute(0, 2, 1, 3)
        if self.cfg.use_tree:                                                 # over joints, per frame
            h = self.tree(h.reshape(b * t, NJ, -1), mask=self.tree_mask).reshape(b, t, NJ, -1)
        return h

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """``(B, T, 341)`` -> refined ``(B, T, 341)``."""
        z = normalize_rot6d(z.float())
        rot = gather_rot(z)
        h = self._features(rot)
        if self.cfg.use_motion_ctx:
            h = h + self.ctx_mlp(h.mean(dim=(1, 2)))[:, None, None, :]
        weights = torch.softmax(self.sel_head(h) + self.sel_joint_bias.view(1, 1, NJ, -1), dim=-1)
        smoothed = (self.bank(rot) * weights.unsqueeze(-2)).sum(-1)          # per-joint, per-frame mix
        return scatter_rot(z, _orthonormalize(smoothed))


@torch.no_grad()
def refine_sequence(model: TemporalRefiner, z: torch.Tensor, window: int = 32, hop: int = 16) -> torch.Tensor:
    """Refine a clip of any length with Hann-weighted overlapping windows.

    ``z (T, 341)`` -> ``(T, 341)``. The refiner was trained on 32-frame windows.
    """
    t = z.shape[0]
    if t <= window:
        return model(z[None])[0]
    w = torch.hann_window(window, periodic=False, device=z.device).clamp(min=1e-3)[:, None]
    out, acc = torch.zeros_like(z), torch.zeros(t, 1, device=z.device)
    starts = list(range(0, t - window + 1, hop))
    if starts[-1] != t - window:
        starts.append(t - window)
    for s in starts:
        out[s:s + window] += model(z[None, s:s + window])[0] * w
        acc[s:s + window] += w
    return out / acc.clamp(min=1e-6)
