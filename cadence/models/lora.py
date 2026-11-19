"""Low-rank adapters (LoRA, Hu et al. 2022) for the frozen RADIO backbone.

The hand pathway carries its own LoRA on the shared encoder. The adapters are
switched on only while encoding hand crops and switched off for the full-body
crop, so the per-frame estimate is unaffected by the hand pathway.
"""
from typing import List, Set

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """``y = W x + b + (alpha / rank) * B A x`` around a frozen ``nn.Linear``."""

    def __init__(self, original: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.original = original
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, original.in_features))
        self.lora_B = nn.Parameter(torch.zeros(original.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.enabled = True                       # runtime switch, see module docstring
        for p in self.original.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.original(x)
        if self.enabled:
            out = out + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return out

    @property
    def weight(self):
        return self.original.weight

    @property
    def bias(self):
        return self.original.bias


def apply_lora_to_radio(radio: nn.Module, rank: int = 8, alpha: float = 16.0,
                        targets: Set[str] = frozenset({"qkv", "proj"})) -> List[nn.Parameter]:
    """Wrap the attention projections of every ViT block (adaptors are skipped)."""
    skip = ("adaptor", "dino", "sam", "summary")
    params = []
    device = next(radio.parameters()).device
    for name, module in list(radio.named_modules()):
        if any(k in name.lower() for k in skip):
            continue
        for t in targets:
            child = getattr(module, t, None)
            if isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, rank, alpha).to(device)
                setattr(module, t, wrapped)
                params += [wrapped.lora_A, wrapped.lora_B]
    return params


def set_lora_enabled(root: nn.Module, enabled: bool) -> None:
    """Switch every LoRA adapter under ``root`` on or off."""
    for m in root.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled
