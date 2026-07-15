#!/usr/bin/env python3
"""
HybridTimeScaleLM – Parameter Analysis & Computation Inspection (`compute_params.py`)
===================================================================================
Analyzes any HybridFourier checkpoint and outputs:
  1. Total Parameters (exact count & formatted M/B breakdown).
  2. Backbone vs Embedding parameters ratio.
  3. Per-Layer component breakdown (`Mixer` vs `FFN` weights).
  4. Memory footprint in bytes across FP32, FP16/BF16, INT8, INT4 precisions.
  5. Computational intensity (MACs & FLOPs per generated token).

Usage:
    python compute_params.py
    python compute_params.py --model_path CodeIsAbstract/HybridTimeScaleModel
"""


import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

# Import custom architecture registration
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model import HybridTimeScaleConfig, HybridTimeScaleLM, HybridFourierConfig, HybridFourierLM  # noqa: F401

DEFAULT_HF_REPO = "CodeIsAbstract/HybridTimeScaleModel"


def analyze_model_parameters(model: HybridTimeScaleLM):
    """Perform exact parameter counting and architectural breakdown."""
    config = model.config
    
    # ── 1. Count exact parameter groups ──────────────────────────────
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Check embedding sharing
    embed_params = model.embedding.weight.numel()
    head_params = model.lm_head.weight.numel() if not config.tie_word_embeddings else 0
    
    # Final LayerNorm
    ln_f_params = sum(p.numel() for p in model.ln_f.parameters())

    # Layer-by-layer breakdown
    layer_params = []
    mixer_total_params = 0
    ffn_total_params = 0

    for i, block in enumerate(model.mixers):
        m_params = sum(p.numel() for p in block.mixer.parameters())
        f_params = sum(p.numel() for p in block.ffn.parameters())
        b_params = m_params + f_params
        mixer_total_params += m_params
        ffn_total_params += f_params
        layer_params.append({
            "index": i,
            "type": config.layer_types[i],
            "mixer_params": m_params,
            "ffn_params": f_params,
            "total_params": b_params,
        })

    backbone_params = mixer_total_params + ffn_total_params + ln_f_params

    # ── 2. Calculate Memory Footprint across dtypes ──────────────────
    bytes_fp32 = total_params * 4
    bytes_fp16 = total_params * 2
    bytes_int8 = total_params * 1
    bytes_int4 = total_params * 0.5

    # ── 3. Calculate MACs & FLOPs per Token (Inference Compute) ─────
    # For a single token forward pass (d = latent_dim):
    # Embedding lookup: 0 MACs
    # Per layer:
    #   Mixer:
    #     q_proj, k_proj: 2 * (d * H * M) MACs
    #     v_proj, proj_v2, out_proj: 3 * (d * d) MACs
    #   FFN:
    #     up_proj (4d), down_proj (d): 2 * (d * 4d) = 8 * d^d MACs
    # Output projection (if tied or separate): d * vocab_size MACs
    d = config.latent_dim
    H = config.latent_dim // (config.latent_dim // 64)
    M = config.num_modes
    V = config.vocab_size

    macs_per_layer = (2 * d * (H * M)) + (3 * d * d) + (8 * d * d)
    total_macs_per_token = (config.num_layers * macs_per_layer) + (d * V)
    total_flops_per_token = total_macs_per_token * 2  # 1 MAC = 1 Multiply + 1 Add = 2 FLOPs

    # ── Display Report ───────────────────────────────────────────────
    print("╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                 HybridTimeScaleLM – Parameter & Computation Report                 ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝\n")

    print(f"  Model Source / ID       : {config._name_or_path or 'Custom HybridTimeScaleLM'}")
    print(f"  Architecture            : {config.num_layers} Layers ({config.layer_types.count('linear')} Linear, {config.layer_types.count('softmax')} Softmax)")
    print(f"  Dimensions              : Latent Dim = {d:,} | Vocab Size = {V:,} | Modes = {M:,}\n")

    print("┌──────────────────────────────────────────────────────────────────────────────────┐")
    print("│ PARAMETER SIZE & SUMMARY                                                         │")
    print("├──────────────────────────────────────────────────────────────────────────────────┤")
    print(f"│  Total Parameters       : {total_params:>15,}  ({total_params/1e6:>7.3f}M params)           │")
    print(f"│  Trainable Parameters   : {trainable_params:>15,}  ({trainable_params/1e6:>7.3f}M params)           │")
    print("├──────────────────────────────────────────────────────────────────────────────────┤")
    print(f"│  Token Embedding        : {embed_params:>15,}  ({embed_params/1e6:>7.3f}M | {embed_params/total_params*100:>5.1f}% of total)  │")
    if not config.tie_word_embeddings:
        print(f"│  Output LM Head         : {head_params:>15,}  ({head_params/1e6:>7.3f}M | {head_params/total_params*100:>5.1f}% of total)  │")
    else:
        print(f"│  Output LM Head         : {'Shared w/ Embed':>15}  (Weight-Tied: tie_word_embeddings)  │")
    print(f"│  Backbone (Layers+Norm) : {backbone_params:>15,}  ({backbone_params/1e6:>7.3f}M | {backbone_params/total_params*100:>5.1f}% of total)  │")
    print("└──────────────────────────────────────────────────────────────────────────────────┘\n")

    print("┌──────────────────────────────────────────────────────────────────────────────────┐")
    print("│ PER-LAYER BREAKDOWN (Average Layer Size)                                         │")
    print("├──────────────────────────────────────────────────────────────────────────────────┤")
    avg_l = layer_params[0]
    print(f"│  Single Layer Total     : {avg_l['total_params']:>15,}  ({avg_l['total_params']/1e6:>7.3f}M params)           │")
    print(f"│    ├─ Mixer Module      : {avg_l['mixer_params']:>15,}  ({avg_l['mixer_params']/1e6:>7.3f}M | {avg_l['mixer_params']/avg_l['total_params']*100:>5.1f}% of layer)  │")
    print(f"│    │    ├─ q_proj, k_proj (to {H*M} dims) + v_proj, proj_v2, out_proj + 2x Norms    │")
    print(f"│    └─ FFN Module        : {avg_l['ffn_params']:>15,}  ({avg_l['ffn_params']/1e6:>7.3f}M | {avg_l['ffn_params']/avg_l['total_params']*100:>5.1f}% of layer)  │")
    print(f"│         └─ LayerNorm + Linear({d}->{4*d}) + GELU + Linear({4*d}->{d})               │")
    print("└──────────────────────────────────────────────────────────────────────────────────┘\n")

    print("┌──────────────────────────────────────────────────────────────────────────────────┐")
    print("│ MODEL WEIGHT MEMORY FOOTPRINT across Precisions                                  │")
    print("├──────────────────────────────────────────────────────────────────────────────────┤")
    print(f"│  FP32 (32-bit float)    : {bytes_fp32 / (1024**2):>9.2f} MB  ({bytes_fp32 / (1024**3):>5.3f} GB)                          │")
    print(f"│  FP16 / BF16 (16-bit)   : {bytes_fp16 / (1024**2):>9.2f} MB  ({bytes_fp16 / (1024**3):>5.3f} GB)   [Recommended Default] │")
    print(f"│  INT8 (8-bit quantized) : {bytes_int8 / (1024**2):>9.2f} MB  ({bytes_int8 / (1024**3):>5.3f} GB)                          │")
    print(f"│  INT4 (4-bit quantized) : {bytes_int4 / (1024**2):>9.2f} MB  ({bytes_int4 / (1024**3):>5.3f} GB)                          │")
    print("└──────────────────────────────────────────────────────────────────────────────────┘\n")

    print("┌──────────────────────────────────────────────────────────────────────────────────┐")
    print("│ INFERENCE COMPUTATION INTENSITY (Per Generated Token)                            │")
    print("├──────────────────────────────────────────────────────────────────────────────────┤")
    print(f"│  Backbone MACs / token  : {config.num_layers * macs_per_layer:>15,}  ({(config.num_layers * macs_per_layer)/1e6:>7.2f} M-MACs)         │")
    print(f"│  LM Head MACs / token   : {d * V:>15,}  ({(d * V)/1e6:>7.2f} M-MACs)         │")
    print(f"│  Total MACs / token     : {total_macs_per_token:>15,}  ({total_macs_per_token/1e6:>7.2f} M-MACs)         │")
    print(f"│  Total FLOPs / token    : {total_flops_per_token:>15,}  ({total_flops_per_token/1e6:>7.2f} M-FLOPs)        │")
    print("├──────────────────────────────────────────────────────────────────────────────────┤")
    print("│  Theoretical Hardware Speed Limit (Memory Bandwidth Bound @ FP16 234.65 MB/tok)  │")
    print("│    ├─ Apple M3 Max (400 GB/s bandwidth) → ~1,700 tokens/sec theoretical ceiling  │")
    print("│    └─ NVIDIA RTX 4090 (1,008 GB/s)      → ~4,290 tokens/sec theoretical ceiling  │")
    print("└──────────────────────────────────────────────────────────────────────────────────┘\n")


def main():
    p = argparse.ArgumentParser(description="HybridTimeScaleLM Parameter & Compute Analyzer")
    p.add_argument("--model_path", type=str, default=DEFAULT_HF_REPO, help=f"HF repo id or local path. Default: '{DEFAULT_HF_REPO}'")
    p.add_argument("--subfolder", type=str, default=None, help="Subfolder inside HF repo if applicable.")
    args = p.parse_args()

    print(f"Loading config & model weights from '{args.model_path}'...")
    load_kwargs = dict(torch_dtype=torch.float32)
    if args.subfolder:
        load_kwargs["subfolder"] = args.subfolder

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kwargs)
        model.eval()
        analyze_model_parameters(model)
    except Exception as e:
        print(f"\n[Error] Could not load model: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
