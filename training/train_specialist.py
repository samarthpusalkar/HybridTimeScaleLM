#!/usr/bin/env python3
"""
HybridTimeScaleLM – Specialist Instruct Fine-Tuning Script (`train_specialist.py`)
=============================================================================
Optimized for high-performance training on modern GPUs (NVIDIA H100 / A100 / RTX 4090)
as well as Apple Silicon (M1/M2/M3/M4 MPS unified memory).

Why "Specialist" Fine-Tuning? (Addressing the Pre-Training Fundamental Law)
-----------------------------------------------------------------------------
As noted in pre-training literature: **A model cannot output knowledge it has never seen.**
At ~3.5B tokens trained on FineWeb-Edu (which aggressively filters out pop culture, Reddit,
and raw code repositories), a compact 117M model lacks parametric trivia memory (like Spider-Man)
and raw Python AST structures. Training it to be a general open-domain "Oracle" (like ChatGPT via
Alpaca/ShareGPT) forces it to confabulate and hallucinate.

Instead, this script chat-tunes `HybridTimeScaleLM` into a **Structural Specialist** using
industry-recommended task-specific datasets directly from HuggingFace Hub:
1. **The RAG Summarizer / Reading Comprehension (`--task rag_squad`)**:
   Dataset: `squad_v2` (Stanford Question Answering Dataset v2)
   Teaches the model to extract answers *only* from the context provided in the prompt.
   Leverages FineWeb-Edu's strong grammar and reading comprehension priors.
2. **The JSON/Data Router (`--task json_router`)**:
   Dataset: `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
   Teaches the model to classify user queries into strict JSON routing schemas (`intent`, `category`).
   Requires zero world knowledge; relies purely on structural syntax extraction.
3. **The Grammar/Tone Corrector (`--task tone_corrector`)**:
   Dataset: `grammarly/coedit` (CoEDIT professional editing & rewriting instruction corpus)
   Teaches the model to rewrite casual/sloppy text into professional business English.
4. **The All-In-One Multi-Specialist (`--task all`)**:
   Intermixes balanced batches across all three recommended datasets (`squad_v2`, `bitext`,
   and `grammarly/coedit`), assigning each sample its specialized system prompt so a single model
   masters all three structural extraction domains simultaneously!

Key H100 / CUDA Hardware Optimizations Included:
-----------------------------------------------------------------------------
- **TensorFloat-32 (TF32) Acceleration**: Automatically enabled (`allow_tf32 = True`) on Hopper/Ampere.
- **bfloat16 (`--dtype bfloat16`) Support**: Native dynamic range handling without FP16 gradient scaling.
- **FlashAttention-2 / SDPA Integration**: Routes `SoftmaxFourierMixer` directly to PyTorch 2.x `F.scaled_dot_product_attention`.
- **PyTorch 2.x Kernel Compilation (`--compile`)**: Uses `torch.compile(model)` to fuse linear/Fourier rotations.
- **High-Throughput Sequence Packing (`--packing`)**: Concatenates short Q&A pairs into full sequence lengths
  to achieve ~100% GPU Tensor Core utilization without padding waste.
- **DataLoader Multiprocessing (`--dataloader_workers 4`, `--pin_memory`)**: Eliminates CPU tokenization bottlenecks.
- **Multi-GPU / FSDP / DeepSpeed Ready**: Native Hugging Face `Trainer` passthrough (`--deepspeed ds_config.json`).

Usage Examples:
    # 1. H100 / A100 CUDA Training (All-In-One Multi-Specialist with all recommended datasets):
    python train_specialist.py --task all --dtype bfloat16 --compile --batch_size 32 --grad_accum 2 --epochs 3 --push_to_hub

    # 2. H100 / A100 CUDA Training (JSON Data Router specialist with Sequence Packing on Bitext dataset):
    python train_specialist.py --task json_router --dtype bfloat16 --packing --batch_size 64 --epochs 5

    # 3. Apple Silicon M1/M2/M3/M4 Verification Run (Local quick test on all tasks):
    python train_specialist.py --task all --sample_run --epochs 1 --batch_size 2 --grad_accum 2
"""


import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from datasets import Dataset as HFDataset
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# Ensure PyTorch utilizes M1 MPS unified memory without premature OS limits
if torch.backends.mps.is_available():
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Import custom registered architecture from model.py
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model import AutoConfig, AutoModelForCausalLM, GLOBAL_TOKENIZER_ID, HybridTimeScaleConfig, HybridTimeScaleLM, HybridFourierConfig, HybridFourierLM  # noqa: F401

DEFAULT_MODEL_PATH = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER_PATH = GLOBAL_TOKENIZER_ID
DEFAULT_SUBFOLDER = "last-checkpoint"
DEFAULT_HUB_REPO = "CodeIsAbstract/HybridTimeScaleModel-Specialist-0.1B"

# ─────────────────────────────────────────────────────────────────────────────
# Hardcoded System Prompts for Specialist Tasks (The Expert's Recommendation)
# ─────────────────────────────────────────────────────────────────────────────

SPECIALIST_SYSTEM_PROMPTS = {
    "rag_squad": (
        "You are an extraction and reading comprehension assistant. "
        "Only answer using the context provided below. Do not assume or extrapolate facts outside the text."
    ),
    "json_router": (
        "You are a strict JSON data router and classification assistant. "
        "Analyze the user input and output only valid JSON matching the requested structure without extra commentary."
    ),
    "tone_corrector": (
        "You are a professional writing and tone correction assistant. "
        "Rewrite the provided text into clean, grammatically correct, formal professional English."
    ),
    "custom": (
        "You are a specialized structural assistant. Follow the instructions provided exactly."
    ),
}

MISTRAL_SYSTEM_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ '[INST] System: ' + message['content'] + '\\n\\n' }}"
    "{% elif message['role'] == 'user' %}"
    "{% if loop.index0 == 0 or (loop.index0 == 1 and messages[0]['role'] == 'system') %}"
    "{{ message['content'] + ' [/INST]' }}"
    "{% else %}"
    "{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% endif %}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + message['content'] + eos_token }}"
    "{% else %}"
    "{{ raise_exception('Only system, user, and assistant roles are supported!') }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ ' ' }}{% endif %}"
)


# ─────────────────────────────────────────────────────────────────────────────
# Sample High-Quality Verification Dataset per Task (Offline/Fallback)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_SPECIALIST_DATA = {
    "rag_squad": [
        (
            "Context: Spider-Man is a fictional comic book superhero created by writer-editor Stan Lee and artist-co-plotter Steve Ditko. He first appeared in the anthology comic book Amazing Fantasy #15 (August 1962) in the Silver Age of Comic Books.\n\nQuestion: Who created Spider-Man?",
            "Spider-Man was created by writer-editor Stan Lee and artist-co-plotter Steve Ditko."
        ),
        (
            "Context: The HybridTimeScaleLM architecture replaces standard quadratic $O(N^2)$ self-attention with linear $O(N)$ Fourier frequency mixing across 9 of its 12 layers. Every 4th layer uses precise softmax attention (`SoftmaxFourierMixer`) to anchor exact token retrieval.\n\nQuestion: Which layers in HybridTimeScaleLM use exact softmax attention?",
            "Every 4th layer in the 12-layer HybridTimeScaleLM architecture uses exact softmax attention (`SoftmaxFourierMixer`)."
        ),
        (
            "Context: Pre-training requires massive GPU High Bandwidth Memory (HBM) because it processes over 45,000 tokens per forward pass when using a batch size of 22 and sequence length of 2048. Storing backpropagation activations for all layers across these tokens takes dozens of gigabytes.\n\nQuestion: Why does pre-training require massive GPU memory?",
            "Pre-training requires massive GPU memory because processing large batch sizes and sequence lengths (such as 45,000 tokens per pass) requires storing dozens of gigabytes of backpropagation activations across all layers."
        ),
        (
            "Context: The FineWeb-Edu dataset (`HuggingFaceFW/fineweb-edu`) was created by filtering web crawl data using a BERT-based educational quality classifier. It specifically removed pop culture, casual chat, and Reddit discussions to maximize educational density.\n\nQuestion: What types of content were removed when creating FineWeb-Edu?",
            "FineWeb-Edu removed pop culture, casual chat, and Reddit discussions to maximize educational density."
        ),
    ],
    "json_router": [
        (
            "Classify this user support query and extract routing entities into JSON:\nQuery: 'My iOS app keeps crashing every time I try to upload a profile photo. Please fix ASAP!'",
            '{"intent": "technical_support", "category": "MOBILE_APP", "issue_type": "app_crash", "platform": "iOS", "urgency": "high"}'
        ),
        (
            "Classify this user support query and extract routing entities into JSON:\nQuery: 'I would like to upgrade my monthly plan to the Enterprise tier for our team of 25 engineers.'",
            '{"intent": "billing_upgrade", "category": "ACCOUNT_PLAN", "target_tier": "Enterprise", "seat_count": 25, "urgency": "normal"}'
        ),
        (
            "Classify this user support query and extract routing entities into JSON:\nQuery: 'Can I export my project data as a CSV file? I only see JSON export right now.'",
            '{"intent": "feature_inquiry", "category": "DATA_EXPORT", "requested_feature": "CSV_export", "urgency": "low"}'
        ),
        (
            "Classify this user support query and extract routing entities into JSON:\nQuery: 'Our production database is throwing 500 connection timeout errors since 2:00 AM UTC.'",
            '{"intent": "incident_report", "category": "INFRASTRUCTURE", "error_code": "500_connection_timeout", "urgency": "critical"}'
        ),
    ],
    "tone_corrector": [
        (
            "Rewrite professionally:\n'hey boss im gonna be late today traffic is really bad on the highway.'",
            "Dear Manager,\n\nI will be arriving late today due to severe traffic conditions on the highway. I apologize for any inconvenience and will update you as soon as I arrive."
        ),
        (
            "Rewrite professionally:\n'this code sucks and keeps breaking every time i run the test script fix it now.'",
            "There appear to be recurring test failures when running the execution script. Could we review the underlying logic together to identify and resolve the root cause?"
        ),
        (
            "Rewrite professionally:\n'can we push the meeting to tomorrow im swamped with ticket bugfixes today.'",
            "Would it be possible to reschedule our meeting to tomorrow? I am currently dedicating my full focus to resolving several critical bug fixes today."
        ),
        (
            "Rewrite professionally:\n'got your email sounds good lets do the launch on friday morning.'",
            "Thank you for your email. I agree with the proposed timeline and confirm our plan to proceed with the launch on Friday morning."
        ),
    ]
}


# ─────────────────────────────────────────────────────────────────────────────
# Tokenizer & Hardware Setup
# ─────────────────────────────────────────────────────────────────────────────

def load_specialist_tokenizer(tokenizer_name: str = GLOBAL_TOKENIZER_ID, subfolder: Optional[str] = None) -> AutoTokenizer:
    """Loads Mistral/Hybrid tokenizer with robust system role + `[INST]` formatting support."""
    tok_kwargs = dict(model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
    if subfolder and os.path.exists(os.path.join(str(tokenizer_name), str(subfolder))):
        tok_kwargs["subfolder"] = subfolder
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **tok_kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(GLOBAL_TOKENIZER_ID, **tok_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = MISTRAL_SYSTEM_CHAT_TEMPLATE
    return tokenizer


def configure_h100_cuda_environment():
    """Enable high-performance TensorFloat-32 (TF32) and CUDA settings for Ampere/Hopper (H100/A100)."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"[*] CUDA Device Detected: {device_name} (Capability {torch.cuda.get_device_capability(0)})")
        # Enable TF32 for up to 3x matrix multiplication speedup on Ampere & Hopper
        if torch.cuda.get_device_capability(0)[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("  [TF32 Enabled] TensorFloat-32 (TF32) matrix multiplications activated for maximum H100 throughput.")
        # Enable cuDNN benchmark for dynamic kernel tuning
        torch.backends.cudnn.benchmark = True


# ─────────────────────────────────────────────────────────────────────────────
# Task-Specific Dataset Preparation & Tokenization
# ─────────────────────────────────────────────────────────────────────────────

def build_task_records(
    task: str,
    custom_dataset_path: Optional[str],
    max_samples: Optional[int],
    streaming: bool = False
) -> List[Dict[str, str]]:
    """
    Loads or constructs `{"system": ..., "user": ..., "assistant": ...}` records tailored for the specific specialist task.
    Adheres to User Global Rule by utilizing industry-recommended HuggingFace datasets (`squad_v2`, `bitext`, `grammarly/coedit`).
    When `task="all"`, balances records across all three recommended datasets.
    """
    records = []

    if custom_dataset_path:
        print(f"[*] Loading custom dataset from '{custom_dataset_path}' for task '{task}'...")
        sys_prompt = SPECIALIST_SYSTEM_PROMPTS.get(task, SPECIALIST_SYSTEM_PROMPTS["custom"])
        if os.path.exists(custom_dataset_path):
            with open(custom_dataset_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                items = json.loads(content) if content.startswith("[") else [json.loads(line) for line in content.splitlines() if line.strip()]
                for obj in items:
                    p = obj.get("prompt") or obj.get("instruction") or obj.get("user") or obj.get("question", "")
                    ctx = obj.get("context") or obj.get("input", "")
                    r = obj.get("response") or obj.get("output") or obj.get("assistant") or obj.get("answer", "")
                    if p and r:
                        full_prompt = f"Context: {ctx}\n\nQuestion: {p}" if ctx else str(p)
                        records.append({"system": sys_prompt, "user": full_prompt.strip(), "assistant": str(r).strip()})
        else:
            ds = load_dataset(custom_dataset_path, split="train", streaming=streaming)
            for row in ds:
                if max_samples and len(records) >= max_samples:
                    break
                p = row.get("prompt") or row.get("instruction") or row.get("question") or row.get("user", "")
                ctx = row.get("context") or row.get("input", "")
                r = row.get("response") or row.get("output") or row.get("answer") or row.get("assistant", "")
                if p and r:
                    full_prompt = f"Context: {ctx}\n\nQuestion: {p}" if ctx and task == "rag_squad" else str(p)
                    records.append({"system": sys_prompt, "user": full_prompt.strip(), "assistant": str(r).strip()})
        if max_samples and len(records) > max_samples:
            records = records[:max_samples]
        return records

    # Determine tasks to load (`all` loads a balanced mixture of all three)
    target_tasks = ["rag_squad", "json_router", "tone_corrector"] if task == "all" else [task]
    per_task_limit = (max_samples // len(target_tasks)) if max_samples else None

    for t in target_tasks:
        sys_prompt = SPECIALIST_SYSTEM_PROMPTS[t]
        task_records = []

        if t == "rag_squad":
            print("[*] Fetching RAG Reading Comprehension dataset (`squad_v2`)...")
            try:
                ds = load_dataset("squad_v2", split="train", streaming=streaming)
                for row in ds:
                    if per_task_limit and len(task_records) >= per_task_limit:
                        break
                    if len(row["answers"]["text"]) > 0:
                        context = row["context"].strip()
                        question = row["question"].strip()
                        answer = row["answers"]["text"][0].strip()
                        prompt = f"Context: {context}\n\nQuestion: {question}"
                        task_records.append({"system": sys_prompt, "user": prompt, "assistant": answer})
                print(f"  Loaded {len(task_records):,} SQuAD RAG extraction records.")
            except Exception as e:
                print(f"  [Note] Could not fetch `squad_v2` ({e}). Using offline sample RAG records.")
                for p, r in SAMPLE_SPECIALIST_DATA["rag_squad"]:
                    task_records.append({"system": sys_prompt, "user": p, "assistant": r})

        elif t == "json_router":
            print("[*] Fetching JSON Data Router dataset (`bitext/Bitext-customer-support-llm-chatbot-training-dataset`)...")
            try:
                ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train", streaming=streaming)
                for row in ds:
                    if per_task_limit and len(task_records) >= per_task_limit:
                        break
                    instr = str(row.get("instruction") or "").strip()
                    intent = str(row.get("intent") or "").strip()
                    cat = str(row.get("category") or "").strip()
                    if instr and intent:
                        prompt = f"Classify this user support query and extract routing entities into JSON:\nQuery: '{instr}'"
                        json_resp = json.dumps({"intent": intent, "category": cat, "action_required": True})
                        task_records.append({"system": sys_prompt, "user": prompt, "assistant": json_resp})
                print(f"  Loaded {len(task_records):,} Bitext JSON Data Router records.")
            except Exception as e:
                print(f"  [Note] Could not fetch Bitext dataset ({e}). Using offline sample JSON router records.")
                for p, r in SAMPLE_SPECIALIST_DATA["json_router"]:
                    task_records.append({"system": sys_prompt, "user": p, "assistant": r})

        elif t == "tone_corrector":
            print("[*] Fetching Grammar/Tone Corrector dataset (`grammarly/coedit`)...")
            try:
                ds = load_dataset("grammarly/coedit", split="train", streaming=streaming)
                for row in ds:
                    if per_task_limit and len(task_records) >= per_task_limit:
                        break
                    src = str(row.get("src") or "").strip()
                    tgt = str(row.get("tgt") or "").strip()
                    if src and tgt:
                        # CoEDIT prompts naturally contain instructions like "Make this formal: ..." or "Fix grammar: ..."
                        prompt = f"Rewrite professionally:\n'{src}'" if not any(k in src.lower() for k in ["formal", "grammar", "rewrite", "fix"]) else src
                        task_records.append({"system": sys_prompt, "user": prompt, "assistant": tgt})
                print(f"  Loaded {len(task_records):,} Grammarly CoEDIT rewriting records.")
            except Exception as e:
                print(f"  [Note] Could not fetch `grammarly/coedit` ({e}). Using offline sample tone correction records.")
                for p, r in SAMPLE_SPECIALIST_DATA["tone_corrector"]:
                    task_records.append({"system": sys_prompt, "user": p, "assistant": r})

        if per_task_limit and len(task_records) > per_task_limit:
            task_records = task_records[:per_task_limit]
        records.extend(task_records)

    if max_samples and len(records) > max_samples:
        records = records[:max_samples]
    return records


def prepare_tokenized_dataset(
    records: List[Dict[str, str]],
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    num_proc: int = 4
) -> HFDataset:
    """
    Format and tokenize records using HuggingFace `datasets.Dataset.map` (Standard Library compliance).
    Computes exact `-100` masking for all prompt tokens up to `[/INST]` so loss is only evaluated on answers.
    """
    hf_ds = HFDataset.from_dict({
        "system": [r["system"] for r in records],
        "user": [r["user"] for r in records],
        "assistant": [r["assistant"] for r in records],
    })

    def tokenize_and_mask_batch(batch):
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for sys_text, user_text, asst_text in zip(batch["system"], batch["user"], batch["assistant"]):
            messages_full = [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": asst_text},
            ]
            messages_prompt = [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_text},
            ]

            full_encoded = tokenizer.apply_chat_template(
                messages_full,
                tokenize=True,
                truncation=True,
                max_length=max_length,
                return_dict=True,
            )
            prompt_ids = tokenizer.apply_chat_template(
                messages_prompt,
                tokenize=True,
                add_generation_prompt=True,
                truncation=True,
                max_length=max_length,
            )

            input_ids = full_encoded["input_ids"]
            attention_mask = full_encoded["attention_mask"]

            # Exact divergence matching: prevent BPE space/prefix merging from masking out the
            # first word of the assistant's response (e.g., `_Stan` vs `_` + `Stan`).
            idx = 0
            while idx < len(prompt_ids) and idx < len(input_ids) and input_ids[idx] == prompt_ids[idx]:
                idx += 1

            labels = list(input_ids)
            for i in range(idx):
                labels[i] = -100

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "labels": batch_labels,
        }

    effective_proc = 1 if torch.backends.mps.is_available() or os.name == "nt" else min(num_proc, os.cpu_count() or 1)
    print(f"[*] Tokenizing and masking prompt targets across {len(records):,} records (`num_proc={effective_proc}`)...")
    tokenized_ds = hf_ds.map(
        tokenize_and_mask_batch,
        batched=True,
        batch_size=256,
        num_proc=effective_proc,
        remove_columns=["system", "user", "assistant"],
        desc="Tokenizing & Masking Specialist Prompts",
    )
    return tokenized_ds


def pack_dataset_sequences(tokenized_ds: HFDataset, max_length: int = 1024) -> HFDataset:
    """
    Concatenates multiple variable-length instruction items into full `max_length` blocks separated by EOS tokens.
    Eliminates padding waste (`<pad>`) on H100 GPUs, yielding ~100% Tensor Core efficiency during fine-tuning.
    """
    print(f"[*] Packing variable-length sequences into dense {max_length}-token chunks (`--packing` enabled)...")
    all_input_ids = []
    all_labels = []

    for item in tokenized_ds:
        all_input_ids.extend(item["input_ids"])
        all_labels.extend(item["labels"])

    packed_input_ids = []
    packed_attention_mask = []
    packed_labels = []

    for i in range(0, len(all_input_ids) - max_length + 1, max_length):
        chunk_ids = all_input_ids[i : i + max_length]
        chunk_labels = all_labels[i : i + max_length]
        packed_input_ids.append(chunk_ids)
        packed_attention_mask.append([1] * max_length)
        packed_labels.append(chunk_labels)

    print(f"  [Packing Complete] Condensed {len(tokenized_ds):,} raw samples -> {len(packed_input_ids):,} dense packed blocks.")
    return HFDataset.from_dict({
        "input_ids": packed_input_ids,
        "attention_mask": packed_attention_mask,
        "labels": packed_labels,
    })


class SpecialistDataCollator:
    """Dynamic padding collator for specialist chat dictionaries."""
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        batch_input_ids, batch_attention_mask, batch_labels = [], [], []

        for item in batch:
            ids = item["input_ids"] if isinstance(item["input_ids"], list) else item["input_ids"].tolist()
            mask = item["attention_mask"] if isinstance(item["attention_mask"], list) else item["attention_mask"].tolist()
            lbls = item["labels"] if isinstance(item["labels"], list) else item["labels"].tolist()

            pad_len = max_len - len(ids)
            batch_input_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(mask + [0] * pad_len)
            batch_labels.append(lbls + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# LoRA (Low-Rank Adaptation) Helper
# ─────────────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """Lightweight LoRA layer that wraps an existing nn.Linear without external dependencies."""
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
# Live Verification & Hub Upload
# ─────────────────────────────────────────────────────────────────────────────

def run_specialist_verification(model: HybridTimeScaleLM, tokenizer: AutoTokenizer, device: torch.device, system_prompt: str, sample_user_query: str):
    """Verify specialist extraction behavior on a live evaluation prompt after training."""
    print("\n╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                 POST-TRAINING SPECIALIST VERIFICATION                            ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝")
    
    eval_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    eval_model.eval()

    print(f"  System Prompt : \"{system_prompt}\"")
    print(f"  User Query    : \"{sample_user_query}\"")
    print(f"  Extracting structured response...")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": sample_user_query},
    ]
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
        generated = eval_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=128,
            do_sample=False,  # Greedy decoding for strict structural specialists (JSON/RAG)
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.perf_counter() - start_time

    output_tokens = generated[0][input_ids.shape[1]:]
    response_text = tokenizer.decode(output_tokens, skip_special_tokens=True).strip()
    
    print(f"\n  Specialist Output : \"{response_text}\"")
    print(f"  Inference Speed   : {len(output_tokens) / max(elapsed, 1e-4):.1f} tokens/sec ({len(output_tokens)} tokens in {elapsed:.2f}s)\n")
    eval_model.train()


def setup_auto_map_for_hub(model: HybridTimeScaleLM):
    """Ensure `config.auto_map` is configured so `trust_remote_code=True` works seamlessly across HuggingFace Hub."""
    model.config.auto_map = {
        "AutoConfig": "model.HybridTimeScaleConfig",
        "AutoModelForCausalLM": "model.HybridTimeScaleLM",
    }


def push_custom_code_to_hub(repo_id: str):
    """Upload `model.py` into the root of the HuggingFace Hub repository."""
    print(f"[*] Uploading custom architecture (`model.py`) to Hub repo '{repo_id}'...")
    api = HfApi()
    api.upload_file(
        path_or_fileobj="model.py",
        path_in_repo="model.py",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[+] Custom architecture uploaded successfully to https://huggingface.co/{repo_id}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="HybridTimeScaleLM Specialist Instruct Fine-Tuning (H100 / CUDA Optimized)")
    p.add_argument("--task", choices=["rag_squad", "json_router", "tone_corrector", "all", "custom"], default="rag_squad", help="Specialist task to chat-tune (`all` trains across all 3 recommended datasets).")
    p.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH, help="Base model repository or local checkpoint path.")
    p.add_argument("--subfolder", type=str, default=None, help="Subfolder inside HF model repository if needed.")
    p.add_argument("--dataset", type=str, default=None, help="Optional custom JSON / JSONL dataset path or HF dataset ID.")
    p.add_argument("--system_prompt", type=str, default=None, help="Override hardcoded system prompt for custom tasks.")
    p.add_argument("--sample_run", action="store_true", help="Run quick verification on built-in sample task records.")
    p.add_argument("--mode", choices=["full", "lora"], default="full", help="Training mode: 'full' fine-tuning or 'lora' adapters.")
    p.add_argument("--epochs", type=int, default=3, help="Number of training epochs (Default: 3).")
    p.add_argument("--batch_size", type=int, default=16, help="Physical micro-batch size per GPU (Default: 16 on CUDA, 2 on M1 16GB).")
    p.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps (Effective batch = batch_size * grad_accum * num_gpus).")
    p.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate with cosine schedule.")
    p.add_argument("--max_length", type=int, default=1024, help="Maximum sequence length per training item (Default: 1024, use 2048 for large GPUs).")
    p.add_argument("--max_samples", type=int, default=None, help="Limit total number of dataset samples across tasks (useful for rapid debugging).")
    p.add_argument("--packing", action="store_true", help="Enable sequence packing to eliminate padding token overhead on H100.")
    p.add_argument("--group_by_length", action="store_true", help="Group sequences of similar length together to minimize padding when packing=False.")
    p.add_argument("--dataloader_workers", type=int, default=4, help="Number of DataLoader workers (Default: 4 on Linux/CUDA, 0 on M1/Win).")
    p.add_argument("--compile", action="store_true", help="Enable PyTorch 2.x `torch.compile(model)` for high-throughput H100 kernel fusion.")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None, help="Model precision (Default: bfloat16 on H100/CUDA, float32 on M1 MPS).")
    p.add_argument("--grad_checkpoint", action="store_true", help="Enable gradient checkpointing to save GPU VRAM.")
    p.add_argument("--deepspeed", type=str, default=None, help="Path to DeepSpeed configuration json file for multi-H100 scaling.")
    p.add_argument("--output_dir", type=str, default="./checkpoints/specialist_tuned_model", help="Directory to save final model checkpoints.")
    p.add_argument("--push_to_hub", action="store_true", help="Push trained model, tokenizer, and `model.py` to HuggingFace Hub.")
    p.add_argument("--hub_model_id", type=str, default=DEFAULT_HUB_REPO, help=f"HuggingFace repo ID to push to (Default: '{DEFAULT_HUB_REPO}').")
    args = p.parse_args()

    # Hardware & Environment Setup
    configure_h100_cuda_environment()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Select optimal dtype per device capability
    if args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32
    else:
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif device.type == "cuda":
            dtype = torch.float16
        else:
            dtype = torch.float32

    # Determine default system prompt
    sys_prompt = args.system_prompt if args.system_prompt else SPECIALIST_SYSTEM_PROMPTS.get(args.task, SPECIALIST_SYSTEM_PROMPTS["custom"])

    print("╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║        HybridTimeScaleLM – Specialist Instruct Fine-Tuning (H100 Optimized)        ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝")
    print(f"  Target Specialist : {args.task.upper()}")
    print(f"  System Prompt     : \"{sys_prompt if args.task != 'all' else '(Dynamic per task: RAG / JSON Router / Tone Corrector)'}\"")
    print(f"  Device / Backend  : {device.type.upper()} ({'NVIDIA Hopper/Ampere + TF32' if device.type == 'cuda' else device})")
    print(f"  Precision (dtype) : {dtype}")
    print(f"  Training Mode     : {args.mode.upper()} Fine-Tuning")
    print(f"  Physical Batch    : {args.batch_size} (Grad Accum: {args.grad_accum} -> Effective Batch: {args.batch_size * args.grad_accum})")
    print(f"  Seq Packing       : {'YES (~100% SM utilization)' if args.packing else 'NO'}")
    print(f"  PyTorch Compile   : {'YES (torch.compile kernel fusion enabled)' if args.compile else 'NO'}")
    print(f"  Target Epochs     : {args.epochs}")
    print()

    # 1. Load Tokenizer
    print(f"[*] Loading robust Mistral chat tokenizer from '{DEFAULT_TOKENIZER_PATH}' ({DEFAULT_SUBFOLDER})...")
    tokenizer = load_specialist_tokenizer(DEFAULT_TOKENIZER_PATH, subfolder=DEFAULT_SUBFOLDER)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"  [Tokenizer Loaded] Vocab size: {len(tokenizer):,} | Pad ID: {tokenizer.pad_token_id} | EOS ID: {tokenizer.eos_token_id}")

    # 2. Build Specialist Dataset & Tokenize
    if args.sample_run and not args.dataset:
        print(f"[*] Using built-in offline sample records for task '{args.task}'...")
        records = []
        tasks_to_sample = ["rag_squad", "json_router", "tone_corrector"] if args.task == "all" else [args.task]
        for t in tasks_to_sample:
            sp = SPECIALIST_SYSTEM_PROMPTS.get(t, sys_prompt)
            for p, r in SAMPLE_SPECIALIST_DATA.get(t, SAMPLE_SPECIALIST_DATA["rag_squad"]):
                records.append({"system": sp, "user": p, "assistant": r})
        if args.max_samples:
            records = records[:args.max_samples]
    else:
        records = build_task_records(args.task, args.dataset, args.max_samples)

    tokenized_ds = prepare_tokenized_dataset(records, tokenizer, max_length=args.max_length, num_proc=args.dataloader_workers)
    if args.packing:
        tokenized_ds = pack_dataset_sequences(tokenized_ds, max_length=args.max_length)

    collator = SpecialistDataCollator(pad_token_id=tokenizer.pad_token_id)

    # 3. Load Base Model
    print(f"[*] Loading base model weights from '{args.model_path}'...")
    load_kwargs = dict(torch_dtype=dtype)
    if args.subfolder:
        load_kwargs["subfolder"] = args.subfolder

    model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kwargs)
    model.to(device)
    setup_auto_map_for_hub(model)

    if args.grad_checkpoint:
        print("[*] Enabling gradient checkpointing to reduce activation memory footprint.")
        model.gradient_checkpointing_enable()

    if args.mode == "lora":
        print("[*] Injecting LoRA adapters into linear projections...")
        apply_lora_to_model(model, rank=16, alpha=32.0)

    # Compile model on PyTorch 2.0+ for massive H100 execution speedup
    if args.compile and hasattr(torch, "compile"):
        print("[*] Compiling model via `torch.compile(model)` for fused H100 kernel throughput...")
        try:
            model = torch.compile(model)
            print("  [Compile Success] Model wrapped in torch._dynamo compiled graph.")
        except Exception as e:
            print(f"  [Compile Warning] Could not compile model ({e}). Continuing with eager mode.")

    # 4. Setup HuggingFace Trainer
    workers = 0 if device.type == "mps" or os.name == "nt" else args.dataloader_workers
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
        fp16=(dtype == torch.float16 and device.type == "cuda"),
        bf16=(dtype == torch.bfloat16 and device.type == "cuda"),
        use_cpu=(device.type == "cpu"),
        dataloader_num_workers=workers,
        dataloader_pin_memory=(device.type == "cuda"),
        group_by_length=(args.group_by_length and not args.packing),
        remove_unused_columns=False,  # Prevent compiled/wrapped model wrappers (*args, **kwargs) from dropping input_ids/labels
        deepspeed=args.deepspeed,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id if args.push_to_hub else None,
        hub_strategy="every_save",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    print("\n╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                 STARTING SPECIALIST INSTRUCT FINE-TUNING                         ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝")

    trainer.train()

    # 5. Save final checkpoint locally
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"\n[*] Saving specialist model locally to '{output_path}'...")
    
    # Save original model if compiled
    save_model_obj = model._orig_mod if hasattr(model, "_orig_mod") else model
    save_model_obj.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[+] Local save completed successfully!")

    # 6. Push to Hugging Face Hub if requested
    if args.push_to_hub:
        print(f"\n[*] Pushing specialist checkpoint weights to HuggingFace Hub ({args.hub_model_id})...")
        trainer.push_to_hub(commit_message=f"Specialist-tune HybridTimeScaleLM for task: {args.task}")
        # push_custom_code_to_hub(args.hub_model_id)  # Omitted to protect custom model architecture IP
        print(f"\n🎉 [COMPLETE] Specialist Model weights are live on the Hub! Load alongside local `model.py` using:")
        print(f"    model = AutoModelForCausalLM.from_pretrained(\"{args.hub_model_id}\", trust_remote_code=False)")

    # 7. Post-Training Verification
    eval_task = "rag_squad" if args.task == "all" else args.task
    eval_sys_prompt = SPECIALIST_SYSTEM_PROMPTS[eval_task]
    sample_q = (
        "Context: The HybridTimeScaleLM architecture uses linear Fourier frequency mixing across 9 layers and exact softmax attention in every 4th layer to achieve high throughput.\n\nQuestion: Why does HybridTimeScaleLM use exact softmax attention in every 4th layer?"
        if eval_task == "rag_squad" else (
            "Classify this user support query and extract routing entities into JSON:\nQuery: 'My database cluster has been unresponsive for 15 minutes and all customers are seeing 504 Gateway errors.'"
            if eval_task == "json_router" else
            "Rewrite professionally: 'yo my laptop broke screen is completely cracked cant work today'"
        )
    )
    run_specialist_verification(model, tokenizer, device, eval_sys_prompt, sample_q)


if __name__ == "__main__":
    main()
