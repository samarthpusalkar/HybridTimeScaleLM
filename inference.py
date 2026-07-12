#!/usr/bin/env python3
"""
HybridFourierLM – Inference Script
====================================
Loads the model from HuggingFace Hub (or local path) and runs inference.

Supports:  Apple-Silicon MPS  ·  CUDA  ·  CPU

Usage examples:
    # Interactive REPL (model fetched from HuggingFace)
    python inference.py --interactive

    # Single prompt
    python inference.py --prompt "Once upon a time"

    # Stream tokens live
    python inference.py --prompt "The meaning of life is" --stream

    # Use a specific checkpoint subfolder on HF
    python inference.py --prompt "Hello" --subfolder last-checkpoint

    # Use a local checkpoint instead
    python inference.py --model_path ./my_local_checkpoint --prompt "Hello"

    # Force device / dtype
    python inference.py --prompt "Hello" --device cpu --dtype float16

    # Greedy decoding
    python inference.py --prompt "Hello" --greedy

    # Batch prompts from file
    python inference.py --prompts_file prompts.txt --output_file results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from huggingface_hub import hf_hub_download

# ── Import & register the custom model classes ──────────────────────
# This import triggers AutoConfig.register / AutoModelForCausalLM.register
from model import HybridFourierConfig, HybridFourierLM  # noqa: F401
from transformers import AutoConfig, AutoModelForCausalLM


# ──────────────────────────────────────────────────────────────────────
# Defaults
# ──────────────────────────────────────────────────────────────────────

DEFAULT_HF_REPO = "CodeIsAbstract/HybridTimeScaleModel"
# The tokenizer (Mistral-v0.3 based) is saved inside the HF repo itself
# at the last-checkpoint/ subfolder.  Loading from there avoids a
# sentencepiece/protobuf version conflict that can happen when pulling
# directly from "mistralai/Mistral-7B-v0.3".
DEFAULT_TOKENIZER = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER_SUBFOLDER = "last-checkpoint"


# ──────────────────────────────────────────────────────────────────────
# Device / dtype helpers
# ──────────────────────────────────────────────────────────────────────

def resolve_device(requested: str | None) -> torch.device:
    """Pick the best available device, respecting the user's preference."""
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

    # Defaults: MPS safest with float32; CUDA prefers bfloat16/float16.
    if device.type == "mps":
        return torch.float32
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


# ──────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(
    model_path: str | None,
    tokenizer_name: str,
    device: torch.device,
    dtype: torch.dtype,
    subfolder: str | None = None,
    tokenizer_subfolder: str | None = None,
) -> tuple:
    """
    Load a HybridFourierLM checkpoint and its tokenizer.

    model_path : HF repo id  (e.g. "CodeIsAbstract/HybridTimeScaleModel")
                 or a local directory path.
    tokenizer_name : HF repo id for the tokenizer or a local path.
    subfolder : optional subfolder inside the HF repo for the *model*
                (e.g. "last-checkpoint" to load the training checkpoint).
    tokenizer_subfolder : optional subfolder inside the tokenizer repo
                          (e.g. "last-checkpoint" where tokenizer.json lives).
    """
    source = model_path or DEFAULT_HF_REPO

    print(f"\n{'─'*60}")
    print(f"  Model source   : {source}" + (f"  (subfolder: {subfolder})" if subfolder else ""))
    print(f"  Tokenizer      : {tokenizer_name}" + (f"  (subfolder: {tokenizer_subfolder})" if tokenizer_subfolder else ""))
    print(f"  Device         : {device}")
    print(f"  Dtype          : {dtype}")
    print(f"{'─'*60}\n")

    t0 = time.perf_counter()

    # ── Tokenizer ────────────────────────────────────────────────────
    # The tokenizer_config.json saved in the repo has an invalid
    # tokenizer_class ("TokenizersBackend"), so AutoTokenizer fails.
    # Instead we download the raw tokenizer.json and build a
    # PreTrainedTokenizerFast directly.
    tok_label = f"'{tokenizer_name}'" + (f" / {tokenizer_subfolder}" if tokenizer_subfolder else "")
    print(f"[tokenizer] Loading from {tok_label} ...")

    try:
        # Try downloading tokenizer.json from the HF repo
        dl_kwargs = dict(
            repo_id=tokenizer_name,
            filename="tokenizer.json",
        )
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
        # Fallback: try AutoTokenizer (works for local paths or standard repos)
        print(f"[tokenizer] Fast-tokenizer download failed ({e}), falling back to AutoTokenizer...")
        tok_kwargs = dict(
            model_max_length=int(1e9),
            use_fast=True,
            add_prefix_space=False,
        )
        if tokenizer_subfolder:
            tok_kwargs["subfolder"] = tokenizer_subfolder
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **tok_kwargs)

    # Ensure pad_token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"[tokenizer] pad_token was None → set to eos_token "
              f"('{tokenizer.eos_token}', id={tokenizer.eos_token_id})")

    print(f"[tokenizer] Loaded  vocab_size={len(tokenizer)}  "
          f"pad={tokenizer.pad_token_id}  bos={tokenizer.bos_token_id}  "
          f"eos={tokenizer.eos_token_id}")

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
    print(f"[model] Config → latent_dim={model.config.latent_dim}  "
          f"num_layers={model.config.num_layers}  "
          f"num_modes={model.config.num_modes}  "
          f"vocab_size={model.config.vocab_size}\n")

    return model, tokenizer


# ──────────────────────────────────────────────────────────────────────
# Generation
# ──────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    do_sample: bool = True,
    stream: bool = False,
) -> str:
    """
    Generate text from a prompt.

    Returns the decoded continuation only (prompt is stripped).
    When `stream=True`, tokens are printed one-by-one to stdout.
    """
    inputs = tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    prompt_len = input_ids.shape[1]

    # ── Streaming path (manual token-by-token loop) ──────────────────
    # ── Streaming path (manual token-by-token loop) ──────────────────
    if stream:
        generated_ids = input_ids.clone()
        current_mask = attention_mask.clone()
        printed_text = tokenizer.decode(generated_ids[0, :prompt_len], skip_special_tokens=False)

        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated_ids, attention_mask=current_mask)
            next_logits = outputs.logits[:, -1, :]  # (B, V)

            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated_ids[0].tolist()):
                    if next_logits[0, token_id] > 0:
                        next_logits[0, token_id] /= repetition_penalty
                    else:
                        next_logits[0, token_id] *= repetition_penalty

            # Temperature + sampling
            if do_sample and temperature > 0:
                next_logits = next_logits / temperature

                # Top-k
                if top_k > 0:
                    indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][:, -1:]
                    next_logits[indices_to_remove] = float("-inf")

                # Top-p (nucleus)
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                    probs = torch.softmax(sorted_logits, dim=-1)
                    cumulative = torch.cumsum(probs, dim=-1)
                    remove_mask = cumulative - probs > top_p
                    sorted_logits[remove_mask] = float("-inf")
                    next_logits = sorted_logits.scatter(1, sorted_idx, sorted_logits)

                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            # Stop on EOS before appending/printing
            if next_token.item() == tokenizer.eos_token_id:
                break

            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            current_mask = torch.cat(
                [current_mask, torch.ones((1, 1), device=device, dtype=current_mask.dtype)],
                dim=1,
            )

            # Decode full generated sequence and slice off what we already printed
            full_decoded = tokenizer.decode(generated_ids[0], skip_special_tokens=False)
            tok_str = full_decoded[len(printed_text):]
            printed_text = full_decoded

            sys.stdout.write(tok_str)
            sys.stdout.flush()

        sys.stdout.write("\n")
        continuation = tokenizer.decode(
            generated_ids[0, prompt_len:], skip_special_tokens=True,
        )
        return continuation

    # ── Non-streaming path (HF .generate()) ──────────────────────────
    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        temperature=temperature if do_sample else 1.0,
        top_k=top_k if do_sample else 0,
        top_p=top_p if do_sample else 1.0,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    output_ids = model.generate(**gen_kwargs)
    continuation = tokenizer.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True,
    )
    return continuation


# ──────────────────────────────────────────────────────────────────────
# Interactive REPL
# ──────────────────────────────────────────────────────────────────────

def interactive_loop(model, tokenizer, device, args):
    """Simple REPL for chatting with the model."""
    print("╔═════════════════════════════════════════════════════════════════════════╗")
    print("║        HybridFourierLM – Interactive Inference (`inference.py`)         ║")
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
            print(f"\033[2m[Prefilling {prompt_tokens} prompt tokens...]\033[0m")

        t0 = time.perf_counter()
        output = generate_text(model, tokenizer, prompt, device, **gen_params)
        elapsed = time.perf_counter() - t0

        if not args.stream:
            print(f"\n\033[1;32m{output}\033[0m")

        output_tokens = len(tokenizer.encode(output))
        tok_s = output_tokens / elapsed if elapsed > 0 else 0
        print(f"\033[2m[{output_tokens} tokens · {elapsed:.2f}s · {tok_s:.1f} tok/s]\033[0m")


# ──────────────────────────────────────────────────────────────────────
# Batch inference
# ──────────────────────────────────────────────────────────────────────

def batch_inference(model, tokenizer, device, args):
    """Process a file of prompts, one per line."""
    prompts = Path(args.prompts_file).read_text().strip().splitlines()
    print(f"[batch] {len(prompts)} prompts loaded from {args.prompts_file}\n")

    results = []
    gen_params = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        do_sample=not args.greedy,
        stream=False,
    )

    for i, prompt in enumerate(prompts, 1):
        prompt = prompt.strip()
        if not prompt:
            continue

        t0 = time.perf_counter()
        output = generate_text(model, tokenizer, prompt, device, **gen_params)
        elapsed = time.perf_counter() - t0

        print(f"[{i}/{len(prompts)}] ({elapsed:.2f}s) {prompt[:60]}...")
        results.append({
            "prompt": prompt,
            "output": output,
            "elapsed_seconds": round(elapsed, 3),
        })

    # Write results
    out_path = args.output_file or "results.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[batch] Results saved to {out_path}")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HybridFourierLM inference – MPS / CUDA / CPU\n\n"
                    f"Default model : {DEFAULT_HF_REPO}\n"
                    f"Default tokenizer : {DEFAULT_TOKENIZER}",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # ── Model source ─────────────────────────────────────────────────
    p.add_argument(
        "--model_path", type=str, default=None,
        help=f"HuggingFace repo id or local path.\n"
             f"Default: '{DEFAULT_HF_REPO}'",
    )
    p.add_argument(
        "--subfolder", type=str, default=None,
        help="Subfolder inside the HF repo to load from.\n"
             "e.g. 'last-checkpoint' to load the training checkpoint.",
    )
    p.add_argument(
        "--tokenizer", type=str, default=DEFAULT_TOKENIZER,
        help=f"Tokenizer HF repo id or local path.\n"
             f"Default: '{DEFAULT_TOKENIZER}'",
    )
    p.add_argument(
        "--tokenizer_subfolder", type=str, default=DEFAULT_TOKENIZER_SUBFOLDER,
        help=f"Subfolder inside the tokenizer repo where tokenizer files live.\n"
             f"Default: '{DEFAULT_TOKENIZER_SUBFOLDER}'",
    )

    # ── Mode ─────────────────────────────────────────────────────────
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prompt", type=str, default=None,
                       help="Single prompt to generate from.")
    mode.add_argument("--interactive", "-i", action="store_true",
                       help="Launch interactive REPL.")
    mode.add_argument("--prompts_file", type=str, default=None,
                       help="Path to a file with one prompt per line (batch mode).")

    # ── Hardware ─────────────────────────────────────────────────────
    p.add_argument("--device", type=str, default=None,
                    help="Force device: 'mps', 'cuda', 'cuda:1', 'cpu'.\n"
                         "Auto-detected if omitted (MPS → CUDA → CPU).")
    p.add_argument("--dtype", type=str, default=None,
                    choices=["float32", "float16", "bfloat16"],
                    help="Model precision.\n"
                         "Defaults: MPS→float32, CUDA→bfloat16, CPU→float32.")

    # ── Generation params ────────────────────────────────────────────
    p.add_argument("--max_new_tokens", type=int, default=256,
                    help="Maximum new tokens to generate (default: 256).")
    p.add_argument("--temperature", type=float, default=0.8,
                    help="Sampling temperature (default: 0.8).")
    p.add_argument("--top_k", type=int, default=50,
                    help="Top-k filtering (default: 50, 0 to disable).")
    p.add_argument("--top_p", type=float, default=0.95,
                    help="Nucleus (top-p) sampling (default: 0.95).")
    p.add_argument("--repetition_penalty", type=float, default=1.2,
                    help="Repetition penalty (default: 1.1, 1.0 to disable).")
    p.add_argument("--greedy", action="store_true",
                    help="Use greedy decoding (argmax, no sampling).")
    p.add_argument("--stream", action="store_true",
                    help="Stream tokens to stdout one-by-one.")

    # ── Batch output ─────────────────────────────────────────────────
    p.add_argument("--output_file", type=str, default=None,
                    help="Output file for batch mode (default: results.jsonl).")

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

    # ── Dispatch ─────────────────────────────────────────────────────
    if args.interactive:
        interactive_loop(model, tokenizer, device, args)

    elif args.prompts_file:
        batch_inference(model, tokenizer, device, args)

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
        output = generate_text(model, tokenizer, args.prompt, device, **gen_params)
        elapsed = time.perf_counter() - t0

        if not args.stream:
            print(output)

        output_tokens = len(tokenizer.encode(output))
        tok_s = output_tokens / elapsed if elapsed > 0 else 0
        print(f"\n[{output_tokens} tokens · {elapsed:.2f}s · {tok_s:.1f} tok/s]",
              file=sys.stderr)

    else:
        # Default to interactive if no mode specified
        interactive_loop(model, tokenizer, device, args)


if __name__ == "__main__":
    main()
