#!/usr/bin/env python3
"""
HybridFourierLM – Linear Attention & KV Caching Inference (`linear_inference.py`)
===================================================================================
Takes advantage of the HybridFourier architecture's 9 Linear Fourier layers and
3 Softmax Fourier layers to perform fast, O(1) memory per step generation on linear
layers via Recurrent Linear Attention State (`S` matrix and `Z` vector accumulator)
and standard exact KV caching (`K, V` tensors) on the 3 softmax layers.

Key Advantages over standard full-sequence generation:
  1. 75% reduction in cached sequence memory (9 out of 12 layers store fixed O(1) state).
  2. O(1) compute per generated token on all 9 Linear layers instead of O(L^2)/O(L).
  3. Exact mathematical equivalence to non-cached forward pass (verifiable with `--verify`).

Supports:  Apple-Silicon MPS  ·  CUDA  ·  CPU

Usage examples:
    # Interactive REPL with Linear + KV Caching
    python linear_inference.py --interactive --stream

    # Single prompt generation
    python linear_inference.py --prompt "Once upon a time" --max_new_tokens 100

    # Verify exact mathematical and logit equivalence vs non-cached generation
    python linear_inference.py --verify --prompt "The secret to happiness is"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast

# ── Import custom model classes without modifying model.py ──────────
from model import HybridFourierConfig, HybridFourierLM  # noqa: F401
from transformers import AutoConfig, AutoModelForCausalLM


# ──────────────────────────────────────────────────────────────────────
# Defaults
# ──────────────────────────────────────────────────────────────────────

DEFAULT_HF_REPO = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER_SUBFOLDER = "last-checkpoint"


# ──────────────────────────────────────────────────────────────────────
# Device & Dtype Helpers
# ──────────────────────────────────────────────────────────────────────

def resolve_device(requested: str | None) -> torch.device:
    """Pick the best available device, respecting user preference."""
    if requested:
        dev = torch.device(requested)
        print(f"[device] Using requested device: {dev}")
        return dev

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        print(f"[device] Apple-Silicon MPS detected → {dev}")
        return dev

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[device] CUDA detected → {dev}  ({torch.cuda.get_device_name(0)})")
        return dev

    dev = torch.device("cpu")
    print(f"[device] Falling back to → {dev}")
    return dev


def resolve_dtype(requested: str | None, device: torch.device) -> torch.dtype:
    """Choose a safe default dtype for the device."""
    if requested:
        mapping = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if requested not in mapping:
            raise ValueError(f"Unsupported dtype '{requested}'. Choose from {list(mapping)}")
        return mapping[requested]

    if device.type == "mps":
        return torch.float32
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


# ──────────────────────────────────────────────────────────────────────
# Model & Tokenizer Loading
# ──────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(
    model_path: str | None,
    tokenizer_name: str,
    device: torch.device,
    dtype: torch.dtype,
    subfolder: str | None = None,
    tokenizer_subfolder: str | None = None,
) -> tuple[HybridFourierLM, any]:
    """Load HybridFourierLM and fast tokenizer cleanly."""
    source = model_path or DEFAULT_HF_REPO

    print(f"\n{'─'*60}")
    print(f"  Model source   : {source}" + (f"  (subfolder: {subfolder})" if subfolder else ""))
    print(f"  Tokenizer      : {tokenizer_name}" + (f"  (subfolder: {tokenizer_subfolder})" if tokenizer_subfolder else ""))
    print(f"  Device         : {device}")
    print(f"  Dtype          : {dtype}")
    print(f"{'─'*60}\n")

    t0 = time.perf_counter()

    # ── Tokenizer ────────────────────────────────────────────────────
    tok_label = f"'{tokenizer_name}'" + (f" / {tokenizer_subfolder}" if tokenizer_subfolder else "")
    print(f"[tokenizer] Loading from {tok_label} ...")

    try:
        dl_kwargs = dict(repo_id=tokenizer_name, filename="tokenizer.json")
        if tokenizer_subfolder:
            dl_kwargs["subfolder"] = tokenizer_subfolder

        tokenizer_json_path = hf_hub_download(**dl_kwargs)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_json_path,
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="</s>",
            model_max_length=int(1e9),
            add_prefix_space=False,
            clean_up_tokenization_spaces=False,
        )
        print(f"[tokenizer] Loaded fast tokenizer from {tokenizer_json_path}")
    except Exception as e:
        print(f"[tokenizer] Fast-tokenizer download failed ({e}), falling back to AutoTokenizer...")
        tok_kwargs = dict(model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
        if tokenizer_subfolder:
            tok_kwargs["subfolder"] = tokenizer_subfolder
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **tok_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[tokenizer] Loaded  vocab_size={len(tokenizer)}  pad={tokenizer.pad_token_id}  bos={tokenizer.bos_token_id}  eos={tokenizer.eos_token_id}")

    # ── Model ────────────────────────────────────────────────────────
    load_kwargs = dict(torch_dtype=dtype)
    if subfolder:
        load_kwargs["subfolder"] = subfolder

    print(f"[model] Loading weights from '{source}' ...")
    model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
    model = model.to(device)
    model.eval()

    elapsed = time.perf_counter() - t0
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[model] Loaded {param_count / 1e6:.1f}M parameters in {elapsed:.2f}s")
    print(f"[model] Config → latent_dim={model.config.latent_dim}  num_layers={model.config.num_layers}  num_modes={model.config.num_modes}\n")

    return model, tokenizer


# ──────────────────────────────────────────────────────────────────────
# Linear Attention & KV Caching Evaluation Engine
# ──────────────────────────────────────────────────────────────────────

class CachedHybridFourierEngine:
    """
    Wraps a loaded HybridFourierLM to execute prefill and step-by-step decoding
    using exact O(1) recurrent linear attention states (for `LinearFourierMixer`)
    and O(L) exact KV caches (for `SoftmaxFourierMixer`).
    """

    def __init__(self, model: HybridFourierLM):
        self.model = model
        self.config = model.config
        self.mixers = model.mixers
        self.ln_f = model.ln_f
        self.lm_head = model.lm_head
        self.embedding = model.embedding

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[tuple]]:
        """
        Process the prompt (length P) in a single parallel forward pass and
        extract exact initial state for all 12 layers:
          - For Linear layers: `("linear", S, Z)`
             where `S` is [B, H, 2M, D_head] and `Z` is [B, H, 2M]
          - For Softmax layers: `("softmax", K_cache, V_cache)`
             where `K_cache` is [B, P, H, 2M] and `V_cache` is [B, P, H, D_head]
        Returns: (logits_for_last_prompt_token, past_key_values)
        """
        B, P = input_ids.shape
        z = self.embedding(input_ids)
        past_key_values = []

        for block in self.mixers:
            m = block.mixer
            norm_x = m.norm_in(z)
            v1 = m.v_proj(norm_x)
            v1_heads = v1.view(B, P, m.num_heads, m.head_dim)

            t = (torch.arange(P, device=input_ids.device, dtype=norm_x.dtype) / m.time_scale).view(-1, 1)
            omega_t = 2 * math.pi * t * m.frequencies.unsqueeze(0)  # [P, num_modes]
            U = torch.cos(omega_t).unsqueeze(0).unsqueeze(2)        # [1, P, 1, num_modes]
            V = torch.sin(omega_t).unsqueeze(0).unsqueeze(2)        # [1, P, 1, num_modes]

            if block.is_softmax:
                Q = m.q_proj(norm_x).view(B, P, m.num_heads, m.num_modes)
                K = m.k_proj(norm_x).view(B, P, m.num_heads, m.num_modes)
                Q_rot = torch.cat([Q * U, Q * V], dim=-1)           # [B, P, H, 2M]
                K_rot = torch.cat([K * U, K * V], dim=-1)           # [B, P, H, 2M]
                past_key_values.append(("softmax", K_rot.detach(), v1_heads.detach()))
            else:
                # Linear layer: compute rotary K for all prompt tokens and sum up recurrent state
                K = F.elu(m.k_proj(norm_x)).view(B, P, m.num_heads, m.num_modes) + 1.0
                K_rot = torch.cat([K * U, K * V], dim=-1)           # [B, P, H, 2M]
                
                # Z accumulator: sum over sequence dimension
                Z_prev = K_rot.sum(dim=1).float().detach()          # [B, H, 2M]
                # S accumulator: sum of outer products K_rot_j^T @ v1_heads_j
                if P > 1024:
                    S_prev = torch.zeros((B, m.num_heads, 2 * m.num_modes, m.head_dim), device=input_ids.device, dtype=torch.float32)
                    for j_start in range(0, P, 1024):
                        j_end = min(j_start + 1024, P)
                        S_prev += torch.einsum('b j h m, b j h d -> b h m d', K_rot[:, j_start:j_end].float(), v1_heads[:, j_start:j_end].float())
                else:
                    S_prev = torch.einsum('b j h m, b j h d -> b h m d', K_rot.float(), v1_heads.float())
                S_prev = S_prev.detach()
                past_key_values.append(("linear", S_prev, Z_prev))

            # Run full layer forward for prompt tokens to feed into next layer
            z = block(z)

        z_final = self.ln_f(z)
        next_logits = self.lm_head(z_final[:, -1:, :])              # [B, 1, V]
        return next_logits, past_key_values

    @torch.inference_mode()
    def decode_step(
        self,
        input_id: torch.Tensor,
        past_key_values: list[tuple],
        t_pos: int,
    ) -> tuple[torch.Tensor, list[tuple]]:
        """
        Evaluate a single new token at time step `t_pos` (O(1) memory & compute
        on linear layers; exact cached KV attention on softmax layers).
        Returns: (next_logits, updated_key_values)
        """
        B = input_id.shape[0]
        z = self.embedding(input_id)                                # [B, 1, C]
        updated_key_values = []

        for layer_idx, block in enumerate(self.mixers):
            m = block.mixer
            norm_x = m.norm_in(z)                                   # [B, 1, C]

            # Compute Q, K, v1, v2 for the single current token
            if block.is_softmax:
                Q = m.q_proj(norm_x).view(B, 1, m.num_heads, m.num_modes)
                K = m.k_proj(norm_x).view(B, 1, m.num_heads, m.num_modes)
            else:
                Q = F.elu(m.q_proj(norm_x)).view(B, 1, m.num_heads, m.num_modes) + 1.0
                K = F.elu(m.k_proj(norm_x)).view(B, 1, m.num_heads, m.num_modes) + 1.0

            v1 = m.v_proj(norm_x)
            v1_heads = v1.view(B, 1, m.num_heads, m.head_dim)
            v2 = m.activation(m.proj_v2(norm_x))

            # Rotary rotation specifically at position t_pos
            t_scalar = float(t_pos) / m.time_scale
            omega_t = 2 * math.pi * t_scalar * m.frequencies.view(1, 1, 1, -1)
            U = torch.cos(omega_t)                                  # [1, 1, 1, num_modes]
            V = torch.sin(omega_t)                                  # [1, 1, 1, num_modes]

            Q_rot = torch.cat([Q * U, Q * V], dim=-1)               # [B, 1, H, 2M]
            K_rot = torch.cat([K * U, K * V], dim=-1)               # [B, 1, H, 2M]

            state_type = past_key_values[layer_idx][0]

            if state_type == "linear":
                _, S_prev, Z_prev = past_key_values[layer_idx]
                K_rot_f = K_rot.squeeze(1).float()                  # [B, H, 2M]
                v1_heads_f = v1_heads.squeeze(1).float()            # [B, H, head_dim]

                # Update O(1) recurrent linear state
                Z_new = Z_prev + K_rot_f                            # [B, H, 2M]
                delta_S = torch.einsum('b h m, b h d -> b h m d', K_rot_f, v1_heads_f)
                S_new = S_prev + delta_S                            # [B, H, 2M, head_dim]
                updated_key_values.append(("linear", S_new, Z_new))

                # Compute linear attention output using S_new and Z_new
                Q_rot_f = Q_rot.squeeze(1).float()                  # [B, H, 2M]
                num = torch.einsum('b h m, b h m d -> b h d', Q_rot_f, S_new) / math.sqrt(m.num_modes * 2)
                denom = (Q_rot_f * Z_new).sum(dim=-1, keepdim=True) / math.sqrt(m.num_modes * 2)
                denom = denom.clamp(min=1e-4)

                v1_token_mixed = (num / denom).to(norm_x.dtype).view(B, 1, m.channels)
            else:
                _, K_cache, V_cache = past_key_values[layer_idx]
                # Append new token to KV cache
                K_new = torch.cat([K_cache, K_rot], dim=1)          # [B, L_prev+1, H, 2M]
                V_new = torch.cat([V_cache, v1_heads], dim=1)       # [B, L_prev+1, H, head_dim]
                updated_key_values.append(("softmax", K_new, V_new))

                # Softmax attention against exact cached KV sequence
                Q_b = Q_rot.transpose(1, 2)                         # [B, H, 1, 2M]
                K_b = K_new.transpose(1, 2)                         # [B, H, L_new, 2M]
                V_b = V_new.transpose(1, 2)                         # [B, H, L_new, head_dim]

                scale = 1.0 / math.sqrt(m.num_modes * 2)
                scores = torch.matmul(Q_b, K_b.transpose(-2, -1)) * scale  # [B, H, 1, L_new]
                attn_weights = F.softmax(scores, dim=-1)
                v1_token_mixed = torch.matmul(attn_weights, V_b).transpose(1, 2).reshape(B, 1, m.channels)

            v1_token_mixed = m.dropout(v1_token_mixed)
            v3 = v1_token_mixed * v2
            mixer_out = m.norm_out(m.out_proj(v3)) + z
            z = mixer_out + block.ffn(mixer_out)

        z_final = self.ln_f(z)
        next_logits = self.lm_head(z_final[:, -1:, :])
        return next_logits, updated_key_values


# ──────────────────────────────────────────────────────────────────────
# Generation Loop with Caching
# ──────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def generate_cached(
    engine: CachedHybridFourierEngine,
    tokenizer: any,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.2,
    do_sample: bool = True,
    stream: bool = False,
) -> str:
    """Generate text using exact Linear Attention Recurrent State + KV Caching."""
    inputs = tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)
    input_ids = inputs["input_ids"].to(device)
    prompt_len = input_ids.shape[1]

    # Prefill prompt tokens simultaneously
    next_logits, past_key_values = engine.prefill(input_ids)

    generated_ids = input_ids.clone()
    printed_text = tokenizer.decode(generated_ids[0, :prompt_len], skip_special_tokens=False) if stream else ""

    for step in range(max_new_tokens):
        # Sample next token from next_logits [B, 1, V]
        step_logits = next_logits[:, -1, :]

        if repetition_penalty != 1.0:
            for token_id in set(generated_ids[0].tolist()):
                if step_logits[0, token_id] > 0:
                    step_logits[0, token_id] /= repetition_penalty
                else:
                    step_logits[0, token_id] *= repetition_penalty

        if do_sample and temperature > 0:
            step_logits = step_logits / temperature

            if top_k > 0:
                indices_to_remove = step_logits < torch.topk(step_logits, top_k)[0][:, -1:]
                step_logits[indices_to_remove] = float("-inf")

            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(step_logits, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(probs, dim=-1)
                remove_mask = cumulative - probs > top_p
                sorted_logits[remove_mask] = float("-inf")
                step_logits = sorted_logits.scatter(1, sorted_idx, sorted_logits)

            probs = torch.softmax(step_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = step_logits.argmax(dim=-1, keepdim=True)

        if next_token.item() == tokenizer.eos_token_id:
            break

        generated_ids = torch.cat([generated_ids, next_token], dim=1)

        if stream:
            full_decoded = tokenizer.decode(generated_ids[0], skip_special_tokens=False)
            tok_str = full_decoded[len(printed_text):]
            printed_text = full_decoded
            sys.stdout.write(tok_str)
            sys.stdout.flush()

        # Step forward with just the single new token at position `prompt_len + step`
        t_pos = prompt_len + step
        next_logits, past_key_values = engine.decode_step(next_token, past_key_values, t_pos=t_pos)

    if stream:
        sys.stdout.write("\n")

    return tokenizer.decode(generated_ids[0, prompt_len:], skip_special_tokens=True)


# ──────────────────────────────────────────────────────────────────────
# Verification of Caching Equivalence vs Non-Cached Forward Pass
# ──────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def verify_equivalence(model: HybridFourierLM, tokenizer: any, device: torch.device, prompt: str):
    """
    Rigorously test exact logit equivalence between full non-cached generation
    (`model.py`) and cached generation (`CachedHybridFourierEngine`).
    Also measures and displays the VRAM / state memory savings!
    """
    print("╔══════════════════════════════════════════════════════════════════════════════╗")
    print("║               Mathematical & VRAM Caching Equivalence Verification             ║")
    print("╚══════════════════════════════════════════════════════════════════════════════╝\n")

    engine = CachedHybridFourierEngine(model)
    inputs = tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)
    input_ids = inputs["input_ids"].to(device)
    prompt_len = input_ids.shape[1]

    print(f"Prompt ({prompt_len} tokens): {repr(prompt)}\n")
    print("Running step-by-step equivalence check for 10 generation steps...\n")

    # Step 0: Prefill check
    t0 = time.perf_counter()
    cached_logits, past_key_values = engine.prefill(input_ids)
    cached_prefill_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    full_out = model(input_ids=input_ids)
    full_prefill_time = time.perf_counter() - t0

    diff = (cached_logits[:, -1, :] - full_out.logits[:, -1, :]).abs().max().item()
    print(f"Step 0 (Prefill {prompt_len} tokens) → Max Logit Diff: {diff:.8f} | "
          f"Cached Prefill: {cached_prefill_time*1000:.2f}ms vs Non-Cached: {full_prefill_time*1000:.2f}ms")

    # Measure memory size of cached state
    linear_state_bytes = 0
    softmax_state_bytes = 0
    num_linear = 0
    num_softmax = 0

    for state in past_key_values:
        if state[0] == "linear":
            num_linear += 1
            linear_state_bytes += state[1].element_size() * state[1].numel() + state[2].element_size() * state[2].numel()
        else:
            num_softmax += 1
            softmax_state_bytes += state[1].element_size() * state[1].numel() + state[2].element_size() * state[2].numel()

    # Step-by-step generation check using greedy tokens to ensure identical trajectories
    current_ids = input_ids.clone()
    max_steps = 10

    for step in range(1, max_steps + 1):
        # Sample greedy token from full model output
        next_token = full_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        current_ids = torch.cat([current_ids, next_token], dim=1)
        t_pos = prompt_len + step - 1

        # Run cached single step
        t0 = time.perf_counter()
        cached_logits, past_key_values = engine.decode_step(next_token, past_key_values, t_pos=t_pos)
        cached_step_time = time.perf_counter() - t0

        # Run non-cached full sequence step
        t0 = time.perf_counter()
        full_out = model(input_ids=current_ids)
        full_step_time = time.perf_counter() - t0

        step_diff = (cached_logits[:, -1, :] - full_out.logits[:, -1, :]).abs().max().item()
        tok_str = repr(tokenizer.decode([next_token.item()]))
        print(f"Step {step:2d} (t_pos={t_pos:3d}, tok={tok_str:<12s}) → Max Logit Diff: {step_diff:.8f} | "
              f"Cached Step: {cached_step_time*1000:.2f}ms vs Non-Cached: {full_step_time*1000:.2f}ms")

    # Compute theoretical and actual KV / State memory comparison at sequence length 1024
    L_eval = 1024
    H = model.config.latent_dim // (model.config.latent_dim // 64)  # num_heads = 12
    D_head = model.config.latent_dim // H
    M2 = model.config.num_modes * 2
    dtype_size = 4 if model.dtype == torch.float32 else 2

    full_kv_memory_1024 = 12 * L_eval * H * (M2 + D_head) * dtype_size / (1024 * 1024)
    cached_memory_1024 = (num_linear * H * (2 * M2 * D_head + M2) * dtype_size + num_softmax * L_eval * H * (M2 + D_head) * dtype_size) / (1024 * 1024)

    print("\n╔══════════════════════════════════════════════════════════════════════════════╗")
    print("║                           Memory & VRAM Comparison Table                       ║")
    print("╚══════════════════════════════════════════════════════════════════════════════╝")
    print(f"  Layers Breakdown : {num_linear} Linear Fourier Layers (O(1) state) + {num_softmax} Softmax Layers (O(L) state)")
    print(f"  Recurrent State per Linear Layer : {(H * (2 * M2 * D_head + M2) * dtype_size) / 1024:.2f} KB (Fixed for ANY sequence length!)")
    print(f"  Total Cache Memory @ SeqLen=1024 : {cached_memory_1024:.2f} MB (Cached) vs {full_kv_memory_1024:.2f} MB (Standard Full KV)")
    print(f"  VRAM Savings on Sequence Caching : {(1.0 - cached_memory_1024 / full_kv_memory_1024) * 100:.1f}% reduction in cached state footprint!\n")


# ──────────────────────────────────────────────────────────────────────
# Interactive REPL
# ──────────────────────────────────────────────────────────────────────

def interactive_loop(engine: CachedHybridFourierEngine, tokenizer: any, device: torch.device, args):
    """Simple REPL for chatting with the model using fast Linear + KV Caching."""
    print("╔═════════════════════════════════════════════════════════════════════════╗")
    print("║      HybridFourierLM – Interactive Inference (`linear_inference.py`)    ║")
    print("║  Powered by O(1) Recurrent Linear Attention & Softmax KV Caching        ║")
    print("║  Commands:  /paste (multi-line)   /file <path>   /clear   /quit         ║")
    print("╚═════════════════════════════════════════════════════════════════════════╝\n")

    gen_params = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        do_sample=not args.greedy,
        stream=args.stream,
    )

    while True:
        try:
            prompt = input("\n\033[1;36m>>> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue
        if prompt.lower() in ("/quit", "/exit", "/q"):
            print("Bye!")
            break
        if prompt.lower() == "/clear":
            print("\033[2J\033[H", end="")
            continue
        if prompt.lower() == "/config":
            print(json.dumps(gen_params, indent=2, default=str))
            continue
        if prompt.lower().startswith("/file "):
            filepath = prompt[6:].strip().strip("'\"")
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    prompt = f.read().strip()
                print(f"\033[2m[Loaded {len(prompt)} characters from '{filepath}']\033[0m")
            except Exception as e:
                print(f"\033[1;31m[Error loading file: {e}]\033[0m")
                continue
        elif prompt.lower() in ("/paste", "/multiline", "/p"):
            print("\033[1;33m[Multi-line Paste Mode active: paste your long prompt below. Type '/end' on a new line when finished]\033[0m")
            lines = []
            while True:
                try:
                    line = input()
                    if line.strip().lower() in ("/end", '"""', "'''"):
                        break
                    lines.append(line)
                except (EOFError, KeyboardInterrupt):
                    break
            prompt = "\n".join(lines).strip()
            if not prompt:
                continue
            print(f"\033[2m[Read {len(prompt)} characters across {len(lines)} lines]\033[0m")

        prompt_tokens = len(tokenizer.encode(prompt))
        if prompt_tokens > 100:
            print(f"\033[2m[Prefilling {prompt_tokens} prompt tokens into O(1) Linear + KV Cache...]\033[0m")

        t0 = time.perf_counter()
        output = generate_cached(engine, tokenizer, prompt, device, **gen_params)
        elapsed = time.perf_counter() - t0

        if not args.stream:
            print(f"\n\033[1;32m{output}\033[0m")

        output_tokens = len(tokenizer.encode(output))
        tok_s = output_tokens / elapsed if elapsed > 0 else 0
        print(f"\033[2m[{output_tokens} tokens · {elapsed:.2f}s · {tok_s:.1f} tok/s (Cached O(1) Linear + KV)]\033[0m")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HybridFourierLM Fast Linear & KV Cached Inference (`linear_inference.py`)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--model_path", type=str, default=None, help=f"HF repo id or local path. Default: '{DEFAULT_HF_REPO}'")
    p.add_argument("--subfolder", type=str, default=None, help="Subfolder inside HF repo (e.g. 'last-checkpoint').")
    p.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER, help=f"Tokenizer HF repo id. Default: '{DEFAULT_TOKENIZER}'")
    p.add_argument("--tokenizer_subfolder", type=str, default=DEFAULT_TOKENIZER_SUBFOLDER, help=f"Subfolder for tokenizer. Default: '{DEFAULT_TOKENIZER_SUBFOLDER}'")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prompt", type=str, default=None, help="Single prompt to generate from.")
    mode.add_argument("--interactive", "-i", action="store_true", help="Launch interactive REPL.")

    p.add_argument("--verify", action="store_true", help="Run strict mathematical & logit equivalence verification vs non-cached forward pass.")

    p.add_argument("--device", type=str, default=None, help="Device: 'mps', 'cuda', 'cpu'. Auto-detected if omitted.")
    p.add_argument("--dtype", type=str, default=None, choices=["float32", "float16", "bfloat16"], help="Model precision.")

    p.add_argument("--max_new_tokens", type=int, default=256, help="Maximum new tokens to generate (default: 256).")
    p.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (default: 0.8).")
    p.add_argument("--top_k", type=int, default=50, help="Top-k filtering (default: 50).")
    p.add_argument("--top_p", type=float, default=0.95, help="Nucleus (top-p) sampling (default: 0.95).")
    p.add_argument("--repetition_penalty", type=float, default=1.2, help="Repetition penalty (default: 1.2).")
    p.add_argument("--greedy", action="store_true", help="Use greedy decoding (argmax).")
    p.add_argument("--stream", action="store_true", help="Stream tokens live.")

    return p


def main():
    args = build_parser().parse_args()

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    model, tokenizer = load_model_and_tokenizer(
        model_path=args.model_path,
        tokenizer_name=args.tokenizer,
        device=device,
        dtype=dtype,
        subfolder=args.subfolder,
        tokenizer_subfolder=args.tokenizer_subfolder,
    )

    engine = CachedHybridFourierEngine(model)

    if args.verify:
        prompt_text = args.prompt or "The secret to understanding the universe is"
        verify_equivalence(model, tokenizer, device, prompt_text)
    elif args.interactive:
        interactive_loop(engine, tokenizer, device, args)
    elif args.prompt:
        gen_params = dict(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            do_sample=not args.greedy,
            stream=args.stream,
        )
        t0 = time.perf_counter()
        output = generate_cached(engine, tokenizer, args.prompt, device, **gen_params)
        elapsed = time.perf_counter() - t0

        if not args.stream:
            print(output)

        output_tokens = len(tokenizer.encode(output))
        tok_s = output_tokens / elapsed if elapsed > 0 else 0
        print(f"\n[{output_tokens} tokens · {elapsed:.2f}s · {tok_s:.1f} tok/s (Cached O(1) Linear + KV)]", file=sys.stderr)
    else:
        interactive_loop(engine, tokenizer, device, args)


if __name__ == "__main__":
    main()
