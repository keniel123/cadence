"""Frozen C-RADIOv4-SO400M backbone (NVIDIA RADIO) with DINOv3 and SAM adaptors.

RADIO is loaded through ``torch.hub``. By default the repository and weights are
fetched from GitHub (``NVlabs/RADIO``) on first use and cached under
``$TORCH_HOME``. To run fully offline, set ``CADENCE_RADIO_REPO`` to a local clone
of the RADIO repository and ``CADENCE_RADIO_WEIGHTS`` to the checkpoint file.
"""
import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

MODEL_VERSION = "c-radio_v4-so400m"
PATCH_SIZE = 16
BACKBONE_DIM = 1152          # spatial feature width of the ViT
DINO_DIM = 4096              # DINOv3 adaptor summary width
SAM_DIM = 1024               # SAM adaptor summary width
DINO_ADAPTOR, SAM_ADAPTOR = "dino_v3_7b", "sam3"


def _load_radio():
    repo = os.environ.get("CADENCE_RADIO_REPO")
    weights = os.environ.get("CADENCE_RADIO_WEIGHTS")
    kwargs = dict(adaptor_names=[DINO_ADAPTOR, SAM_ADAPTOR], progress=True)
    if repo:
        return torch.hub.load(repo, "radio_model", source="local",
                              version=weights or MODEL_VERSION, strict_checkpoint=True, **kwargs)
    return torch.hub.load("NVlabs/RADIO", "radio_model", version=MODEL_VERSION,
                          trust_repo=True, **kwargs)


class RADIOEncoder(nn.Module):
    """Frozen RADIO feature extractor.

    Returns the DINO and SAM summary vectors and the spatial outputs of the
    requested transformer blocks (``intermediate_indices``), each ``[B, 1152, H/16, W/16]``.
    Input images are RGB in ``[0, 1]``.
    """

    def __init__(self, intermediate_indices: List[int]):
        super().__init__()
        self.intermediate_indices = list(intermediate_indices)
        self.backbone_dim, self.dino_dim, self.sam_dim = BACKBONE_DIM, DINO_DIM, SAM_DIM
        self.radio = _load_radio().eval()
        for p in self.radio.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        final, spatial = self.radio.forward_intermediates(
            x, indices=self.intermediate_indices, return_prefix_tokens=False, norm=False,
            output_fmt="NCHW", intermediates_only=False, aggregation="sparse")
        return {"dino_summary": final[DINO_ADAPTOR].summary,
                "sam_summary": final[SAM_ADAPTOR].summary,
                "intermediates": spatial}


@torch.no_grad()
def merge_backbone_adaptation(encoder: nn.Module, factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> int:
    """Add CADENCE's final-stage low-rank backbone adaptation to the public weights.

    The last training stage adapts RADIO with LoRA (rank 32), which is merged
    into the backbone for inference: ``W <- W + B @ A`` for each adapted linear
    layer. ``factors`` maps parameter names (relative to ``encoder``) to ``(B, A)``.
    """
    params = dict(encoder.named_parameters())
    for name, (b, a) in factors.items():
        w = params[name]
        w.add_((b.double() @ a.double()).to(device=w.device, dtype=w.dtype))
    return len(factors)


def feature_grid(input_size: Tuple[int, int]) -> Tuple[int, int]:
    """Spatial size of RADIO features for an input of ``(H, W)`` pixels."""
    return input_size[0] // PATCH_SIZE, input_size[1] // PATCH_SIZE
