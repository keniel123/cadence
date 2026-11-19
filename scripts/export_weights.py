"""Convert research checkpoints into the released weight files (maintainers only).

    python scripts/export_weights.py --src <old release>/checkpoints --out weights

Produces
    cadence_per_frame.pt   decoder + projections, plus the rank-32 factors of the
                           final-stage backbone adaptation (the public RADIO
                           weights themselves are downloaded from torch.hub)
    hand_pathway.pt        hand pathway + its backbone LoRA
    temporal_refiner.pt    content-adaptive multi-rate temporal refiner (KDR v3)

Only modules used at inference are kept. The scene-context encoder and the
uncertainty head are training-time components and are dropped.
"""
import argparse
from dataclasses import fields
from pathlib import Path

import torch

PER_FRAME_KWARGS = ("input_size", "decoder_dim", "decoder_heads", "decoder_layers", "decoder_ffn_dim",
                    "dropout", "early_layer", "mid_layer", "late_layer", "roi_size", "wrist_roi_start_layer")
PER_FRAME_DROP = ("encoder.radio.", "context_encoder.", "ctx_cam_proj.", "uncertainty_head.")
HAND_KEEP = ("feat_proj.", "kp_pe", "side", "canon_q", "blocks.", "h_abs.", "canon_base")
RANK = 32   # rank of the final-stage backbone LoRA merged into the checkpoint


def export_per_frame(src: Path, out: Path):
    ck = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    from omegaconf import OmegaConf
    cfg = ck["hyper_parameters"]["config"]
    cfg = OmegaConf.to_container(cfg) if not isinstance(cfg, dict) else cfg
    model_cfg = cfg["model"]
    assert model_cfg.get("model_class", "Cadence") == "Cadence", model_cfg.get("model_class")
    config = {k: model_cfg[k] for k in PER_FRAME_KWARGS if k in model_cfg}
    config["input_size"] = tuple(config.get("input_size", (384, 288)))
    sd = {k[len("model."):]: v.clone() for k, v in ck["state_dict"].items()
          if k.startswith("model.") and not k[len("model."):].startswith(PER_FRAME_DROP)}
    backbone = backbone_adaptation(ck["state_dict"])
    torch.save({"config": config, "state_dict": sd, "backbone_adaptation": backbone}, out)
    print(f"[per-frame] {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.1f}M params, "
          f"{len(backbone)} adapted backbone layers -> {out}")


def backbone_adaptation(ckpt_sd, rank: int = RANK, tol: float = 1e-4):
    """Recover the merged backbone LoRA as rank-``rank`` factors (B, A).

    The checkpoint stores RADIO with its final-stage LoRA merged in. We compare
    with the public RADIO weights and factor each difference by SVD; the
    difference is exactly rank 32, so this is lossless up to float precision.
    """
    from cadence.models.radio import RADIOEncoder
    public = RADIOEncoder([8, 17, 26]).state_dict()
    prefix = "model.encoder.radio."
    factors = {}
    for k, v in ckpt_sd.items():
        if not k.startswith(prefix):
            continue
        name = k[len(prefix):]
        d = v.double() - public[name].double()
        if d.abs().max() < tol:
            continue
        if d.ndim != 2:
            raise ValueError(f"unexpected non-matrix backbone change: {name}")
        u, s, vh = torch.linalg.svd(d, full_matrices=False)
        assert s[rank] < 1e-5 * s[0], f"{name} is not rank-{rank}: s[{rank}]={s[rank]:.2e}"
        factors[name] = ((u[:, :rank] * s[:rank]).float().contiguous(), vh[:rank].float().contiguous())
    return factors


def export_hand(src: Path, out: Path):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = {k: v for k, v in ck["state_dict"].items() if k.startswith(HAND_KEEP)}
    torch.save({"layers": ck.get("layers", 4), "state_dict": sd, "lora": ck["lora"],
                "lora_rank": ck.get("lora_rank", 8), "lora_alpha": ck.get("lora_alpha", 16.0)}, out)
    print(f"[hand] {len(sd)} tensors + {len(ck['lora'])} LoRA tensors -> {out}")


def export_temporal(src: Path, out: Path):
    from cadence.models.temporal_refiner import TemporalRefinerConfig
    ck = torch.load(src, map_location="cpu", weights_only=False)
    names = {f.name for f in fields(TemporalRefinerConfig)}
    config = {k: v for k, v in ck["cfg"].items() if k in names}
    assert not ck["cfg"].get("refine_orient", False), "orient residual is not supported"
    sd = ck["state_dict"]
    torch.save({"config": config, "state_dict": sd}, out)
    print(f"[temporal] {len(sd)} tensors, config={config} -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with cadence_base.ckpt, hand_pathway.pt, kdr_v3.pt")
    ap.add_argument("--out", default="weights")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    export_per_frame(src / "cadence_base.ckpt", out / "cadence_per_frame.pt")
    export_hand(src / "hand_pathway.pt", out / "hand_pathway.pt")
    export_temporal(src / "kdr_v3.pt", out / "temporal_refiner.pt")


if __name__ == "__main__":
    main()
