#!/usr/bin/env python3
"""
HybridTimeScaleLM – Instruction & Chat Fine-Tuning via HuggingFace `Trainer`
=============================================================================
Fine-tunes `model.py` (HybridTimeScaleLM) using standard `transformers.Trainer`,
with native support for Hugging Face Hub uploading (`--push_to_hub`) to:
  `CodeIsAbstract/HybridTimeScaleModel-Instruct-Tuned-0.1B`

Why use standard Hugging Face `Trainer`?
-----------------------------------------------------------------------------
1. Battle-Tested Training Loop: Automatically handles gradient accumulation,
   cosine learning rate scheduling, warmup steps, and evaluation check-ups.
2. Hub Integration (`push_to_hub`): Automatically creates and pushes your model
   checkpoint, tokenizer (`tokenizer.json`), config (`config.json`), and
   training metrics directly to HuggingFace Hub.
3. Custom Architecture Registration (`trust_remote_code=True`): Automatically
   sets `config.auto_map` and uploads `model.py` into your Hub repository so
   that anyone can load your instruct-tuned model with a single command:
     `AutoModelForCausalLM.from_pretrained("CodeIsAbstract/HybridTimeScaleModel-Instruct-Tuned-0.1B", trust_remote_code=True)`

Usage Examples:
    # 1. Run a local sample verification using Trainer on M1 MPS:
    python train_chat.py --sample_run --epochs 3 --batch_size 2 --grad_accum 4

    # 2. Fine-tune on your custom JSONL dataset AND push to HuggingFace Hub:
    python train_chat.py --dataset my_chat.jsonl --epochs 5 --push_to_hub

    # 3. Fine-tune using LoRA adapters and push to Hub:
    python train_chat.py --dataset my_chat.jsonl --mode lora --push_to_hub --hub_model_id CodeIsAbstract/HybridTimeScaleModel-Instruct-Tuned-0.1B
"""


import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

# Ensure PyTorch utilizes M1 MPS unified memory without premature OS limits
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Import our custom registered architecture from model.py
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model import AutoConfig, AutoModelForCausalLM, GLOBAL_TOKENIZER_ID, HybridTimeScaleConfig, HybridTimeScaleLM, HybridFourierConfig, HybridFourierLM  # noqa: F401

DEFAULT_MODEL_PATH = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER_PATH = GLOBAL_TOKENIZER_ID
DEFAULT_SUBFOLDER = "last-checkpoint"
DEFAULT_HUB_REPO = "CodeIsAbstract/HybridTimeScaleModel-Instruct-Tuned-0.1B"


# ─────────────────────────────────────────────────────────────────────────────
# Sample Chat Dataset (Built-in high-quality training pairs for verification)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_CHAT_PAIRS = [
    (
        "Who are you and what is your architecture?",
        "I am Antigravity Assistant, an interactable AI assistant powered by the HybridTimeScaleLM architecture! Instead of standard $O(N^2)$ self-attention everywhere, I use a hybrid combination of linear Fourier frequency mixing and causal self-attention across 12 spectral layers."
    ),
    (
        "How do you process sequences across time?",
        "I process sequences by projecting token embeddings across 64 exponential frequency bands (`num_modes=64`) scaled by a temporal parameter (`time_scale=128.0`). This allows my linear mixer layers (`LinearFourierMixer`) to capture long-range dependencies in $O(N)$ linear time without quadratic memory cost."
    ),
    (
        "Can you explain the difference between linear layers and softmax layers in your network?",
        "Certainly! In my 12-layer backbone, 9 layers are `LinearFourierMixer` blocks that perform ultra-fast, numerically stable linear attention using cosine/sine frequency rotations. Every 4th layer (`layer_types='softmax'`) is a `SoftmaxFourierMixer` block that performs exact scaled dot-product attention to precisely anchor precise token-to-token retrieval."
    ),
    (
        "Write a Python function to check if a number is prime.",
        "Here is a clean, optimized Python function to check if a number is prime:\n\n```python\ndef is_prime(n: int) -> bool:\n    if n <= 1:\n        return False\n    if n <= 3:\n        return True\n    if n % 2 == 0 or n % 3 == 0:\n        return False\n    i = 5\n    while i * i <= n:\n        if n % i == 0 or n % (i + 2) == 0:\n            return False\n        i += 6\n    return True\n```"
    ),
    (
        "Why does fine-tuning on my MacBook M1 with 16GB RAM work when pre-training required an NVIDIA H100?",
        "Pre-training requires massive GPU HBM memory because it trains on giant batch sizes (like 22) across very long sequences (2048 tokens), which creates over 45,000 tokens per forward pass! Storing backpropagation activations for 12 layers across 45,000 tokens takes dozens of gigabytes.\n\nIn contrast, during chat fine-tuning on your M1 MacBook, we use physical micro-batches (`batch_size=2`) with shorter conversational sequences (`seq_len=512`). Coupled with gradient accumulation and native Apple AMX FP16 acceleration, the entire training footprint stays under 3.5 GB of RAM!"
    ),
    (
        "What is the capital of France and why is it famous?",
        "The capital of France is Paris. It is renowned worldwide as a global center for art, fashion, gastronomy, and culture. Iconic landmarks like the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral make it one of the most visited cities on Earth."
    ),
    (
        "Can you help me debug a PyTorch MPS out-of-memory error on macOS?",
        "To prevent or resolve PyTorch MPS out-of-memory errors on Apple Silicon:\n1. Set `export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` in your shell to remove upper limits imposed by the OS.\n2. Enable gradient checkpointing (`model.gradient_checkpointing_enable()`) to trade small CPU/GPU recompute time for massive memory savings.\n3. Reduce your physical batch size (e.g., to 2 or 4) and increase `gradient_accumulation_steps` to maintain your desired effective batch size.\n4. Call `torch.mps.empty_cache()` between large evaluation cycles if needed."
    ),
    (
        "Give me three quick tips for writing clean, maintainable Python code.",
        "1. **Use Type Hints and Docstrings:** Explicit type annotations (`def func(x: int) -> str:`) and clear docstrings make your codebase self-documenting and IDE-friendly.\n2. **Follow PEP 8 Style Guide:** Maintain consistent indentation, meaningful variable names (`user_count` instead of `uc`), and modular functions that do one thing well.\n3. **Write Automated Unit Tests:** Use `pytest` to test edge cases and core business logic whenever you add new features or refactor code."
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Robust Tokenizer Loading
# ─────────────────────────────────────────────────────────────────────────────

MISTRAL_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}"
    "{% endif %}"
    "{% if message['role'] == 'user' %}"
    "{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + message['content'] + eos_token }}"
    "{% else %}"
    "{{ raise_exception('Only user and assistant roles are supported!') }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ ' ' }}{% endif %}"
)

def load_robust_tokenizer(tokenizer_name: str = GLOBAL_TOKENIZER_ID, subfolder: Optional[str] = None):
    """
    Loads tokenizer directly using `AutoTokenizer` exactly as in pre-training:
        tokenizer = AutoTokenizer.from_pretrained(..., model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    """
    tok_kwargs = dict(model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
    if subfolder and os.path.exists(os.path.join(str(tokenizer_name), str(subfolder))):
        tok_kwargs["subfolder"] = subfolder
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **tok_kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(GLOBAL_TOKENIZER_ID, **tok_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        tokenizer.chat_template = MISTRAL_CHAT_TEMPLATE
    return tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Universal Dataset Loader (Hub & Local JSONL)
# ─────────────────────────────────────────────────────────────────────────────

def load_chat_dataset_pairs(dataset_arg: str, max_samples: Optional[int] = None, streaming: bool = False) -> List[Tuple[str, str]]:
    """
    Loads chat/instruction pairs from either:
      1. Local JSON / JSONL file path (`os.path.exists`)
      2. Hugging Face Hub dataset ID (e.g. `tatsu-lab/alpaca`, `HuggingFaceH4/ultrachat_200k`,
         `databricks/databricks-dolly-15k`, etc.) via `datasets.load_dataset`.
    """
    pairs = []
    if os.path.exists(dataset_arg):
        print(f"[*] Loading chat pairs from local file: '{dataset_arg}'...")
        with open(dataset_arg, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content.startswith("["):
                items = json.loads(content)
                for obj in items:
                    p_text = obj.get("prompt") or obj.get("instruction") or obj.get("user", "")
                    r_text = obj.get("response") or obj.get("output") or obj.get("assistant", "")
                    if p_text and r_text:
                        pairs.append((str(p_text), str(r_text)))
            else:
                for line in content.splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    p_text = obj.get("prompt") or obj.get("instruction") or obj.get("user", "")
                    r_text = obj.get("response") or obj.get("output") or obj.get("assistant", "")
                    if p_text and r_text:
                        pairs.append((str(p_text), str(r_text)))
        print(f"  Loaded {len(pairs):,} pairs from local file.")
    else:
        print(f"[*] '{dataset_arg}' not found locally. Fetching from HuggingFace Hub via `datasets.load_dataset` (streaming={streaming})...")
        try:
            from datasets import load_dataset
            # Try standard split names
            try:
                ds = load_dataset(dataset_arg, split="train_sft", streaming=streaming)
            except Exception:
                try:
                    ds = load_dataset(dataset_arg, split="train", streaming=streaming)
                except Exception:
                    ds = load_dataset(dataset_arg, streaming=streaming)
                    if isinstance(ds, dict):
                        split_key = "train_sft" if "train_sft" in ds else ("train" if "train" in ds else list(ds.keys())[0])
                        ds = ds[split_key]

            if streaming:
                print(f"  [HF Dataset] Connected to streaming dataset split (`streaming=True`).")
            else:
                try:
                    print(f"  [HF Dataset] Successfully loaded split with {len(ds):,} raw records.")
                except TypeError:
                    print(f"  [HF Dataset] Connected to dataset split.")
            for row in ds:
                if max_samples and len(pairs) >= max_samples:
                    break

                # UltraChat / Messages format (`messages` list of {"role": ..., "content": ...})
                if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
                    m = row["messages"]
                    user_msg = next((item["content"] for item in m if item.get("role") == "user"), None)
                    asst_msg = next((item["content"] for item in m if item.get("role") == "assistant"), None)
                    if user_msg and asst_msg:
                        pairs.append((str(user_msg), str(asst_msg)))
                    continue

                # Alpaca / Dolly / Instruction formats (`instruction`, `input` or `context`, `output` or `response`)
                if "instruction" in row:
                    instr = str(row["instruction"]).strip()
                    context = str(row.get("input") or row.get("context") or "").strip()
                    prompt = f"{instr}\n\n{context}" if context else instr
                    response = str(row.get("output") or row.get("response") or row.get("assistant") or "").strip()
                    if prompt and response:
                        pairs.append((prompt, response))
                    continue

                # Generic fallback check for common prompt/response keys
                p_text = row.get("prompt") or row.get("user") or row.get("question")
                r_text = row.get("response") or row.get("output") or row.get("assistant") or row.get("answer")
                if p_text and r_text:
                    pairs.append((str(p_text), str(r_text)))

            print(f"  Extracted {len(pairs):,} clean instruction-response pairs.")
        except Exception as e:
            print(f"[Error] Failed to load dataset '{dataset_arg}' from HuggingFace Hub: {e}", file=sys.stderr)
            raise e

    if max_samples and len(pairs) > max_samples:
        print(f"  Limiting to top {max_samples:,} samples as requested (`--max_samples {max_samples}`).")
        pairs = pairs[:max_samples]

    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Chat Dataset & Token Masking
# ─────────────────────────────────────────────────────────────────────────────

class InstructionChatDataset(Dataset):
    """
    Formats `(prompt, response)` pairs using `tokenizer.apply_chat_template(...)`
    and computes Cross-Entropy labels where the user prompt tokens up to generation prompt
    are set to `-100` so the model *only* learns to generate assistant answers!
    """

    def __init__(self, pairs: List[Tuple[str, str]], tokenizer: AutoTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        for prompt, response in pairs:
            messages_full = [
                {"role": "user", "content": prompt.strip()},
                {"role": "assistant", "content": response.strip()},
            ]
            messages_prompt = [
                {"role": "user", "content": prompt.strip()},
            ]

            full_encoded = tokenizer.apply_chat_template(
                messages_full,
                tokenize=True,
                truncation=True,
                max_length=max_length,
                return_dict=True,
            )
            encoded_prompt_ids = tokenizer.apply_chat_template(
                messages_prompt,
                tokenize=True,
                add_generation_prompt=True,
                truncation=True,
                max_length=max_length,
            )

            input_ids = full_encoded["input_ids"]
            attention_mask = full_encoded["attention_mask"]

            # Exact divergence matching to prevent BPE space/prefix merging from masking out the first response word
            idx = 0
            while idx < len(encoded_prompt_ids) and idx < len(input_ids) and input_ids[idx] == encoded_prompt_ids[idx]:
                idx += 1

            labels = list(input_ids)
            for i in range(idx):
                labels[i] = -100

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class ChatDataCollator:
    """Dynamic padding collator for instruction chat dictionaries."""
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            batch_input_ids.append(item["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(item["attention_mask"] + [0] * pad_len)
            batch_labels.append(item["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# LoRA (Low-Rank Adaptation) Helper
# ─────────────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """Lightweight LoRA layer that wraps an existing nn.Linear without needing `peft`."""
    def __init__(self, orig_linear: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.orig_linear = orig_linear
        self.orig_linear.weight.requires_grad = False
        if self.orig_linear.bias is not None:
            self.orig_linear.bias.requires_grad = False

        in_features = orig_linear.in_features
        out_features = orig_linear.out_features
        self.rank = rank
        self.scaling = alpha / rank

        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(rank))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.orig_linear(x)
        lora_out = (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out.to(base_out.dtype)


def apply_lora_to_model(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> int:
    """Inject LoRA adapters into all `q_proj`, `k_proj`, `v_proj`, and `out_proj` linear modules."""
    for param in model.parameters():
        param.requires_grad = False

    lora_count = 0
    for block in model.mixers:
        mixer = block.mixer
        for target_name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            if hasattr(mixer, target_name):
                orig_layer = getattr(mixer, target_name)
                if isinstance(orig_layer, nn.Linear):
                    lora_layer = LoRALinear(orig_layer, rank=rank, alpha=alpha)
                    setattr(mixer, target_name, lora_layer)
                    lora_count += 1

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  [LoRA Applied] Injected {lora_count} adapters (rank={rank}).")
    print(f"  [Parameters] Trainable: {trainable_params:,} / Total: {total_params:,} ({trainable_params/total_params*100:.2f}%)")
    return trainable_params


# ─────────────────────────────────────────────────────────────────────────────
# Verification Inference & Hub Upload
# ─────────────────────────────────────────────────────────────────────────────

def run_sample_inference(model: HybridTimeScaleLM, tokenizer: AutoTokenizer, device: torch.device, prompt: str):
    """Run a live verification prompt to show the interactable assistant in action."""
    print("\n╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                 LIVE INFERENCE VERIFICATION (Chat Assistant)                     ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝")
    
    model.eval()
    print(f"  User Prompt : \"{prompt}\"")
    print(f"  Generating response...")

    messages = [{"role": "user", "content": prompt.strip()}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    start_time = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.perf_counter() - start_time

    output_tokens = generated[0][input_ids.shape[1]:]
    response_text = tokenizer.decode(output_tokens, skip_special_tokens=True).strip()
    
    print(f"\n  Assistant   : \"{response_text}\"")
    print(f"  Speed       : {len(output_tokens) / max(elapsed, 1e-4):.1f} tokens/sec ({len(output_tokens)} tokens in {elapsed:.2f}s)\n")
    model.train()


def setup_auto_map_for_hub(model: HybridTimeScaleLM):
    """Ensure `config.auto_map` is configured so `trust_remote_code=True` works across the Hub."""
    model.config.auto_map = {
        "AutoConfig": "model.HybridTimeScaleConfig",
        "AutoModelForCausalLM": "model.HybridTimeScaleLM",
    }


def push_custom_code_to_hub(repo_id: str):
    """Upload `model.py` into the root of the HuggingFace Hub repository."""
    print(f"[*] Uploading custom architecture (`model.py`) to Hub repo '{repo_id}' for `trust_remote_code=True`...")
    api = HfApi()
    api.upload_file(
        path_or_fileobj="model.py",
        path_in_repo="model.py",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[+] Custom code uploaded successfully to https://huggingface.co/{repo_id}")


def main():
    p = argparse.ArgumentParser(description="HybridTimeScaleLM Chat Fine-Tuning via Hugging Face Trainer")
    p.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH, help="Base model repository or checkpoint path.")
    p.add_argument("--subfolder", type=str, default=None, help="Subfolder in HF repo if needed.")
    p.add_argument("--dataset", type=str, default=None, help="Path to custom JSONL chat dataset (`prompt`, `response` keys).")
    p.add_argument("--sample_run", action="store_true", help="Run a quick verification training loop on built-in sample chat pairs.")
    p.add_argument("--mode", choices=["full", "lora"], default="full", help="Training mode: 'full' fine-tuning or 'lora' adapters.")
    p.add_argument("--epochs", type=int, default=2, help="Number of training epochs (Default: 3).")
    p.add_argument("--batch_size", type=int, default=16, help="Physical micro-batch size per step (Default: 2 for M1 16GB).")
    p.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps (Default: 4 -> Effective batch 8).")
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate (Default: 3e-5 for full, or use 1e-4 for lora).")
    p.add_argument("--max_length", type=int, default=1024, help="Maximum sequence length (Default: 1024).")
    p.add_argument("--max_samples", type=int, default=None, help="Maximum number of dataset samples to load (useful for fast experimentation).")
    p.add_argument("--streaming", action="store_true", help="Stream dataset directly from HuggingFace Hub without downloading large files locally.")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None, help="Model dtype (Default: float32 on MPS, bfloat16/float16 on CUDA).")
    p.add_argument("--grad_checkpoint", action="store_true", help="Enable gradient checkpointing to save extra RAM.")
    p.add_argument("--output_dir", type=str, default="./checkpoints/chat_tuned_model", help="Local directory to save checkpoints.")
    p.add_argument("--push_to_hub", action="store_true", help="Automatically push trained model, tokenizer, and `model.py` to HuggingFace Hub.")
    p.add_argument("--hub_model_id", type=str, default=DEFAULT_HUB_REPO, help=f"HuggingFace repo ID to push to (Default: '{DEFAULT_HUB_REPO}').")
    args = p.parse_args()

    # Determine device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Determine dtype (MPS safest with float32 due to AMX/fp16 exponentiation range)
    if args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32
    else:
        dtype = torch.float32 if device.type in ["mps", "cpu"] else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)

    print("╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║          HybridTimeScaleLM – Chat Fine-Tuning via HuggingFace `Trainer`            ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝")
    print(f"  Device              : {device.type.upper()} ({'Apple AMX / Unified Memory' if device.type == 'mps' else device})")
    print(f"  Precision (dtype)   : {dtype}")
    print(f"  Training Mode       : {args.mode.upper()} Fine-Tuning")
    print(f"  Physical Batch Size : {args.batch_size} (Grad Accum: {args.grad_accum} -> Effective Batch: {args.batch_size * args.grad_accum})")
    print(f"  Max Sequence Length : {args.max_length} tokens")
    print(f"  Target Epochs       : {args.epochs}")
    if args.push_to_hub:
        print(f"  Push to Hub         : YES → https://huggingface.co/{args.hub_model_id}")
    else:
        print(f"  Push to Hub         : NO (Use `--push_to_hub` to upload checkpoint to Hub)")
    print()

    # 1. Load Tokenizer
    print(f"[*] Loading Mistral v0.3 tokenizer from '{DEFAULT_TOKENIZER_PATH}' ({DEFAULT_SUBFOLDER})...")
    tokenizer = load_robust_tokenizer(DEFAULT_TOKENIZER_PATH, subfolder=DEFAULT_SUBFOLDER)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"  [Tokenizer Loaded] Vocab size: {len(tokenizer):,} | Pad ID: {tokenizer.pad_token_id} | EOS ID: {tokenizer.eos_token_id}")

    # 2. Load Dataset
    pairs = []
    if args.dataset:
        pairs = load_chat_dataset_pairs(args.dataset, max_samples=args.max_samples, streaming=args.streaming)
    else:
        if not args.sample_run:
            print("[Note] No custom --dataset provided. Defaulting to built-in --sample_run verification dataset.")
        pairs = SAMPLE_CHAT_PAIRS
        if args.max_samples:
            pairs = pairs[:args.max_samples]
        print(f"[*] Using built-in sample chat verification dataset ({len(pairs):,} pairs).")

    dataset = InstructionChatDataset(pairs, tokenizer, max_length=args.max_length)
    collator = ChatDataCollator(pad_token_id=tokenizer.pad_token_id)

    # 3. Load Model
    print(f"[*] Loading base model weights from '{args.model_path}'...")
    load_kwargs = dict(torch_dtype=dtype)
    if args.subfolder:
        load_kwargs["subfolder"] = args.subfolder

    model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kwargs)
    model.to(device)

    # Configure auto_map so model can be loaded by anyone from HF Hub
    setup_auto_map_for_hub(model)

    # Gradient checkpointing if requested
    if args.grad_checkpoint:
        print("[*] Enabling gradient checkpointing for memory reduction.")
        model.gradient_checkpointing_enable()

    # Apply LoRA if requested
    if args.mode == "lora":
        print("[*] Injecting LoRA (Low-Rank Adaptation) adapters into linear layers...")
        apply_lora_to_model(model, rank=16, alpha=32.0)

    # 4. Setup HuggingFace Trainer
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_grad_norm=0.5,
        logging_steps=5,
        save_strategy="epoch" if args.epochs > 1 else "no",
        fp16=(dtype == torch.float16 and device.type != "mps"),
        bf16=(dtype == torch.bfloat16),
        use_cpu=(device.type == "cpu"),
        remove_unused_columns=False,  # Prevent compiled/wrapped model wrappers from dropping input_ids/labels
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id if args.push_to_hub else None,
        hub_strategy="every_save",
        report_to="none",  # Avoid wandb/tensorboard errors unless explicitly configured
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    print("\n╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                 STARTING CHAT FINE-TUNING VIA HF `TRAINER`                       ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝")

    trainer.train()

    # 5. Save final checkpoint locally
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"\n[*] Saving locally to '{output_path}'...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[+] Local save completed successfully!")

    # 6. Push to Hugging Face Hub (if requested)
    if args.push_to_hub:
        print(f"\n[*] Pushing model weights and config to HuggingFace Hub ({args.hub_model_id})...")
        trainer.push_to_hub(commit_message="Instruct-tune HybridTimeScaleLM for interactive chat")
        # push_custom_code_to_hub(args.hub_model_id)  # Omitted to protect custom model architecture IP
        print(f"\n🎉 [COMPLETE] Model weights are live on the Hub! Load alongside local `model.py` using:")
        print(f"    model = AutoModelForCausalLM.from_pretrained(\"{args.hub_model_id}\", trust_remote_code=False)")

    # 7. Run verification sample
    print("\n[*] Running post-training verification sample to test assistant behavior...")
    run_sample_inference(
        model,
        tokenizer,
        device,
        prompt="Who are you and what is your architecture?",
    )


if __name__ == "__main__":
    main()
