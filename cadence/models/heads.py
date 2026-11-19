"""Regression heads shared by the per-frame decoder."""
from typing import Optional

import torch
import torch.nn as nn

# First two columns of the 3x3 identity, row-major: the identity 6-D rotation.
IDENTITY_ROT6D = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


class PerJointRotationHead(nn.Module):
    """Token features ``[B, J, D]`` -> 6-D rotations ``[B, J, 6]``.

    A shared MLP plus an optional per-joint bias, so every joint can start from
    its own mean rotation. Zero-initialised weights and an identity bias make the
    untrained head output the identity rotation.
    """

    def __init__(self, d_model: int, hidden_dim: int, n_joints: Optional[int] = None):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 6))
        nn.init.zeros_(self.mlp[-1].weight)
        self.mlp[-1].bias.data.copy_(torch.tensor(IDENTITY_ROT6D))
        self.per_joint_bias = nn.Parameter(torch.zeros(n_joints, 6)) if n_joints else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.mlp(x)
        return out + self.per_joint_bias if self.per_joint_bias is not None else out


class DirectHead(nn.Module):
    """Linear head for camera, shape and expression (zero weights, chosen bias)."""

    def __init__(self, d_model: int, out_dim: int, default_bias: Optional[list] = None):
        super().__init__()
        self.linear = nn.Linear(d_model, out_dim)
        nn.init.zeros_(self.linear.weight)
        if default_bias is None:
            nn.init.zeros_(self.linear.bias)
        else:
            self.linear.bias.data.copy_(torch.tensor(default_bias, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
