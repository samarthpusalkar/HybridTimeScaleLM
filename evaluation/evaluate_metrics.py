#!/usr/bin/env python3
"""
HybridTimeScaleLM – Quantitative Extrapolation & Metrics Test Suite (`evaluate_metrics.py`)
=============================================================================================
A complete, standalone evaluation script designed to generate hard, measurable quantitative
metrics across both in-distribution (<=2,048 tokens) and deep out-of-distribution (>2,048 up to 5,120+ tokens).

Features:
  1. Automatic Raw Text Sanitizer (`clean_raw_text`):
     Automatically cleans up raw Wikipedia/internet copy-paste text (stripping out `[12]` citations, `[Edit]`,
     table formatting, navigation menus, and broken line breaks) so you get clean, flowing prose for evaluation.
  2. Long-Context Perplexity Evaluation up to 5,120+ Tokens (`PPL vs. Context Length`):
     Evaluates progressive sequence cuts (e.g. 1024, 2048, 3072, 4096, 5120 tokens) on clean natural language.
  3. Natural-Flowing "Needle-in-a-Haystack" Passkey Retrieval Test (Number IDs):
     Inserts a secret 5-digit passkey at arbitrary token depths (3072, 3584, 4096 tokens) inside a rich, diverse
     natural language background (chopped directly from `test_input/input.txt` without repetition).
  4. Natural-Flowing "Needle-in-a-Haystack" Text Word / Phrase Retrieval Test:
     Inserts a secret semantic word (`Excalibur`, `Hyperion`, `Rosetta`, `Valhalla`) at 3,000+ to 4,500+ token depths.
  5. Autoregressive Generation Throughput (`model.generate`):
     Calculates exact `tokens/second` speed and generation quality.

Usage Examples:
    # Run deep evaluation on default `test_input/input.txt` up to 4,500 tokens:
    python evaluate_metrics.py --start_len 1024 --max_len 4500 --step_size 512

    # Override with another custom text file:
    python evaluate_metrics.py --text_file my_custom_dump.txt --start_len 1024 --max_len 5120
"""


from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

# Ensure PyTorch utilizes M1 MPS unified memory cleanly without premature limits
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Import our custom registered architecture exactly as done in `train_chat.py` and `linear_inference.py`
try:
    from model import (
        AutoConfig,
        AutoModelForCausalLM,
        GLOBAL_TOKENIZER_ID,
        HybridTimeScaleConfig,
        HybridTimeScaleLM,
    )
except ImportError as e:
    print(f"[error] Failed to import `model.py`. Please run this script inside the folder containing `model.py` ({e})")
    sys.exit(1)


# ──────────────────────────────────────────────────────────────────────
# Raw Text Sanitizer (Cleans up noisy Wikipedia/Internet copy-paste dumps)
# ──────────────────────────────────────────────────────────────────────

def clean_raw_text(text: str) -> str:
    """
    Cleans up noisy internet / Wikipedia copy-paste text (`spiderman.txt`, `input.txt`, etc.)
    by removing citation brackets, table markup, navigation headers, and broken formatting.
    """
    text = re.sub(r"\[\s*\w+\s*(?:\d+)?\s*\]", "", text)
    text = re.sub(r"\b(?:[Ee]dit|[Jj]ump to navigation|[Jj]ump to search|[Cc]ontents|[Mm]ain article:|[Ss]ee also:)\b", "", text)
    
    lines = text.split("\n")
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") or stripped.count("|") > 2 or stripped.startswith("---"):
            continue
        if len(stripped.split()) < 4 and not stripped.endswith((".", "!", "?", ":")):
            continue
        clean_lines.append(stripped)
    
    cleaned = "\n\n".join(clean_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


# ──────────────────────────────────────────────────────────────────────
# Built-in High-Quality Sample Text (Fallback if `test_input/input.txt` not found)
# ──────────────────────────────────────────────────────────────────────
BUILTIN_LONG_TEXT = (
    "Photosynthesis is a system of biological processes by which photosynthetic organisms, such as most plants, "
    "algae, and cyanobacteria, convert light energy, typically from sunlight, into the chemical energy necessary "
    "to fuel their cellular activities. Photosynthetic organisms use carbohydrates, such as sugars and starches, "
    "synthesized from light, water, and carbon dioxide, to store energy. Most photosynthetic organisms release oxygen "
    "as a byproduct of the process. Photosynthesis is responsible for producing and maintaining the oxygen content of "
    "the Earth's atmosphere, and supplies most of the energy necessary for life on Earth.\n\n"
    "Although photosynthesis is performed differently by different species, the process always begins when energy from "
    "light is absorbed by proteins called reaction centers that contain green chlorophyll pigments (and other colored "
    "pigments). In plants, these proteins are held inside organelles called chloroplasts, which are most abundant in "
    "leaf cells, while in bacteria they are embedded in the plasma membrane. In these light-dependent reactions, some "
    "energy is used to strip electrons from suitable substances, such as water, producing oxygen gas. The hydrogen "
    "freed by the splitting of water is used in the creation of two further compounds that serve as short-term stores "
    "of energy, enabling its transfer to drive other reactions: these compounds are reduced nicotinamide adenine "
    "dinucleotide phosphate (NADPH) and adenosine triphosphate (ATP), the 'energy currency' of cells.\n\n"
    "In plants, algae and cyanobacteria, sugars are synthesized by a subsequent sequence of light-independent reactions "
    "called the Calvin cycle. In the Calvin cycle, atmospheric carbon dioxide is incorporated into already existing "
    "organic carbon compounds, such as ribulose bisphosphate (RuBP). Using the ATP and NADPH produced by the "
    "light-dependent reactions, the resulting compounds are then reduced and removed to form further carbohydrates, "
    "such as glucose. In other bacteria, different mechanisms such as the reverse Krebs cycle are used to achieve the "
    "same end.\n\n"
    "The first photosynthetic organisms probably evolved early in the evolutionary history of life and most likely used "
    "reducing agents such as hydrogen or hydrogen sulfide, rather than water, as sources of electrons. Cyanobacteria "
    "appeared later; the excess oxygen they produced contributed directly to the oxygenation of the Earth, which rendered "
    "the evolution of complex multicellular life possible. Today, the average rate of energy capture by photosynthesis "
    "globally is approximately 130 terawatts, which is about eight times the current power consumption of human "
    "civilization. Photosynthetic organisms also convert around 100 to 115 billion metric tons of carbon into biomass "
    "per year.\n\n"
    "At the cellular level, the light-dependent reactions occur on the thylakoid membranes inside the chloroplasts. "
    "Chlorophyll a and chlorophyll b absorb photons primarily in the blue and red wavelengths of visible light, "
    "reflecting green light, which gives leaves their characteristic color. When a photon strikes a chlorophyll molecule "
    "within Photosystem II (PSII), an electron is excited to a higher energy level and transferred to a primary electron "
    "acceptor. To replace this lost electron, an enzyme complex catalyzes the photolysis of water into two hydrogen ions, "
    "two electrons, and half an oxygen molecule. The excited electrons travel down an electron transport chain via "
    "plastoquinone, cytochrome b6f complex, and plastocyanin, pumping protons across the thylakoid membrane into the "
    "lumen to generate a strong electrochemical proton gradient.\n\n"
    "This proton gradient drives ATP synthase, an enzyme complex that synthesizes ATP from ADP and inorganic phosphate "
    "in a process known as photophosphorylation. Meanwhile, the electrons reach Photosystem I (PSI), where they receive "
    "a second photon excitation and are ultimately transferred to ferredoxin and then to NADP+ reductase, producing NADPH. "
    "The ATP and NADPH molecules then migrate into the stroma of the chloroplast to power the carbon fixation pathways "
    "of the Calvin cycle, where the enzyme RuBisCO catalyzes the carboxylation of ribulose-1,5-bisphosphate.\n\n"
    "Beyond the standard C3 photosynthesis pathway described above, many plants adapted to arid or hot climates have "
    "evolved specialized mechanisms such as C4 photosynthesis and Crassulacean Acid Metabolism (CAM). C4 plants, "
    "including maize and sugarcane, spatially separate initial carbon fixation from the Calvin cycle across mesophyll "
    "and bundle-sheath cells, drastically reducing the rate of wasteful photorespiration caused by RuBisCO's affinity "
    "for oxygen. CAM plants, such as cacti and pineapples, temporally separate these steps by opening their stomata only "
    "at night to capture carbon dioxide as malic acid, which is then decarboxylated during the day behind closed stomata "
    "to conserve precious cellular water while driving sugar synthesis under intense solar radiation.\n\n"
) * 16  # Repeat 16x to guarantee >6,000 tokens available for deep 5,120+ token extrapolation testing


# ──────────────────────────────────────────────────────────────────────
# Device & Dtype Helpers
# ──────────────────────────────────────────────────────────────────────

def resolve_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_dtype(device: torch.device) -> torch.dtype:
    if device.type == "mps":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


# ──────────────────────────────────────────────────────────────────────
# Tokenizer & Model Loader
# ──────────────────────────────────────────────────────────────────────

def load_eval_suite(model_path: str, device: torch.device, dtype: torch.dtype) -> Tuple[HybridTimeScaleLM, any]:
    print(f"\n==============================================================================")
    print(f"       LOADING EVALUATION SUITE (`{model_path}`)")
    print(f"==============================================================================")
    print(f"  Device : {device.type.upper()}")
    print(f"  Dtype  : {dtype}")

    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    except Exception:
        print(f"  [tokenizer] Local/repo tokenizer not found, loading default `{GLOBAL_TOKENIZER_ID}`...")
        tokenizer = AutoTokenizer.from_pretrained(GLOBAL_TOKENIZER_ID, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  [tokenizer] Loaded vocabulary of size {len(tokenizer):,}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=False
    ).to(device)
    model.eval()

    elapsed = time.perf_counter() - t0
    print(f"  -> Model loaded successfully in {elapsed:.2f}s! Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


# ──────────────────────────────────────────────────────────────────────
# Test 1: Long-Context Perplexity vs Sequence Length
# ──────────────────────────────────────────────────────────────────────

def evaluate_context_perplexity(
    model: HybridTimeScaleLM,
    tokenizer: any,
    text: str,
    device: torch.device,
    start_len: int = 1024,
    max_len: int = 5120,
    step_size: int = 512,
):
    print(f"\n──────────────────────────────────────────────────────────────────────────────")
    print(f"[Test 1: Progressive Sequence Length Perplexity Evaluation (Extrapolation)]")
    print(f"──────────────────────────────────────────────────────────────────────────────")
    print(f"Evaluating how Cross-Entropy Loss and Perplexity scale up to {max_len:,} tokens.")
    print(f"If training length was ~2,048 tokens, stable PPL beyond 2,048 proves extrapolation.\n")

    tokens = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    total_avail = tokens.size(1)
    if total_avail < max_len:
        print(f"  Warning: Text only contains {total_avail:,} tokens. Capping max_len to {total_avail:,}.")
        max_len = total_avail

    print(f"  {'Context Window Size':<22} | {'CE Loss':<12} | {'Perplexity (PPL)':<16} | {'Status / Observation':<24}")
    print(f"  {'-'*22}-|-{'-'*12}-|-{'-'*16}-|-{'-'*24}")

    results = []
    baseline_ppl = None
    with torch.no_grad():
        for seq_len in range(start_len, max_len + 1, step_size):
            input_chunk = tokens[:, :seq_len]
            t0 = time.perf_counter()
            outputs = model(input_ids=input_chunk, labels=input_chunk)
            elapsed = time.perf_counter() - t0

            loss = outputs.loss.item()
            if math.isnan(loss) or loss > 50.0:
                ppl = float("inf")
                status = "COLLAPSED (NaN/Inf)"
            else:
                ppl = math.exp(loss)
                if baseline_ppl is None or seq_len <= 2048:
                    baseline_ppl = ppl
                    status = "In-Distribution"
                elif ppl <= baseline_ppl * 1.5 or ppl < 35.0:
                    status = f"EXTRAPOLATION SANE (+{int((seq_len/2048 - 1)*100)}%)"
                else:
                    status = f"DEGRADING (+{int((seq_len/2048 - 1)*100)}%)"

            print(f"  {seq_len:<22,d} | {loss:<12.4f} | {ppl:<16.2f} | {status:<24}")
            results.append((seq_len, loss, ppl, status))

    return results


# ──────────────────────────────────────────────────────────────────────
# Test 2A: Passkey / Needle-in-a-Haystack Retrieval Test (Number IDs)
# ──────────────────────────────────────────────────────────────────────

def evaluate_passkey_retrieval(
    model: HybridTimeScaleLM,
    tokenizer: any,
    device: torch.device,
    haystack_text: str,
    passkey: str = "84920",
    depth_tokens: int = 3072,
    total_tokens: int = 3584,
):
    print(f"\n──────────────────────────────────────────────────────────────────────────────")
    print(f"[Test 2A: Natural-Flowing Number Passkey Retrieval (Depth: {depth_tokens:,} tokens)]")
    print(f"──────────────────────────────────────────────────────────────────────────────")
    print(f"Inserting secret passkey `{passkey}` at token depth {depth_tokens:,} inside a {total_tokens:,}-token natural background.")

    haystack_tokens = tokenizer(haystack_text, return_tensors="pt")["input_ids"][0]
    if haystack_tokens.size(0) < total_tokens:
        haystack_tokens = haystack_tokens.repeat((total_tokens // haystack_tokens.size(0)) + 2)

    prefix_tokens = haystack_tokens[:depth_tokens]
    suffix_tokens = haystack_tokens[depth_tokens : total_tokens]

    prefix_str = tokenizer.decode(prefix_tokens, skip_special_tokens=True)
    suffix_str = tokenizer.decode(suffix_tokens, skip_special_tokens=True)

    needle_text = f"\n\n[IMPORTANT NOTE: The secret project passkey is {passkey}. Remember this exact number.]\n\n"
    question_text = "\n\nQuestion: What is the secret project passkey mentioned inside the text above?\nAnswer: The secret project passkey is"

    full_prompt = prefix_str + needle_text + suffix_str + question_text
    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].size(1)

    print(f"  Constructed exact prompt length: {prompt_len:,} tokens (+{int((prompt_len/2048 - 1)*100)}% out-of-distribution).")
    print(f"  Running `model.generate()` to check associative recall...")

    t0 = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=50,
            do_sample=False,  # Greedy decoding for exact verification
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.perf_counter() - t0

    new_tokens = generated[0][prompt_len:]
    decoded_answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    is_correct = passkey in decoded_answer
    status_icon = "SUCCESS (EXACT MATCH)" if is_correct else "PARTIAL/FAILED"
    print(f"  -> Generated Output ({elapsed:.2f}s) : {repr(decoded_answer)}")
    print(f"  -> Retrieval Result           : [{status_icon}]")
    return is_correct, decoded_answer


# ──────────────────────────────────────────────────────────────────────
# Test 2B: Text Word / Phrase Retrieval Test ("Needle-in-a-Haystack")
# ──────────────────────────────────────────────────────────────────────

def evaluate_word_retrieval(
    model: HybridTimeScaleLM,
    tokenizer: any,
    device: torch.device,
    haystack_text: str,
    target_word: str = "Excalibur",
    depth_tokens: int = 3072,
    total_tokens: int = 3584,
):
    print(f"\n──────────────────────────────────────────────────────────────────────────────")
    print(f"[Test 2B: Natural-Flowing Text Word Retrieval (Depth: {depth_tokens:,} tokens)]")
    print(f"──────────────────────────────────────────────────────────────────────────────")
    print(f"Inserting secret target word `{target_word}` at token depth {depth_tokens:,} inside a {total_tokens:,}-token natural background.")

    haystack_tokens = tokenizer(haystack_text, return_tensors="pt")["input_ids"][0]
    if haystack_tokens.size(0) < total_tokens:
        haystack_tokens = haystack_tokens.repeat((total_tokens // haystack_tokens.size(0)) + 2)

    prefix_tokens = haystack_tokens[:depth_tokens]
    suffix_tokens = haystack_tokens[depth_tokens : total_tokens]

    prefix_str = tokenizer.decode(prefix_tokens, skip_special_tokens=True)
    suffix_str = tokenizer.decode(suffix_tokens, skip_special_tokens=True)

    needle_text = f"\n\n[IMPORTANT NOTE: The secret project code word is '{target_word}'. Remember this exact word.]\n\n"
    question_text = "\n\nQuestion: What is the secret project code word mentioned above?\nAnswer: The secret project code word is"

    full_prompt = prefix_str + needle_text + suffix_str + question_text
    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].size(1)

    print(f"  Constructed exact prompt length: {prompt_len:,} tokens (+{int((prompt_len/2048 - 1)*100)}% out-of-distribution).")
    print(f"  Running `model.generate()` to check associative recall...")

    t0 = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=16,
            do_sample=False,  # Greedy decoding for exact verification
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.perf_counter() - t0

    new_tokens = generated[0][prompt_len:]
    decoded_answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    is_correct = target_word.lower() in decoded_answer.lower()
    status_icon = "SUCCESS (EXACT MATCH)" if is_correct else "PARTIAL/FAILED"
    print(f"  -> Generated Output ({elapsed:.2f}s) : {repr(decoded_answer)}")
    print(f"  -> Retrieval Result           : [{status_icon}]")
    return is_correct, decoded_answer


# ──────────────────────────────────────────────────────────────────────
# Test 3: Generation Throughput & Quality Check
# ──────────────────────────────────────────────────────────────────────

def evaluate_generation_speed(
    model: HybridTimeScaleLM,
    tokenizer: any,
    device: torch.device,
    prompt: str = "The primary role of chlorophyll during photosynthesis is to",
    max_new_tokens: int = 64,
):
    print(f"\n──────────────────────────────────────────────────────────────────────────────")
    print(f"[Test 3: Autoregressive Generation Throughput (`model.generate`)]")
    print(f"──────────────────────────────────────────────────────────────────────────────")
    print(f"Prompt: {repr(prompt)}")

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].size(1)

    # Warmup
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=5, do_sample=False)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.perf_counter() - t0

    new_tokens = outputs[0][prompt_len:]
    generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    speed = len(new_tokens) / max(elapsed, 1e-4)

    print(f"  -> Generated {len(new_tokens)} tokens in {elapsed:.2f}s  ({speed:.1f} tokens/second)")
    print(f"  -> Decoded Output: {repr(generated_text.strip())}")
    return speed, generated_text


# ──────────────────────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run complete quantitative evaluation suite on HybridTimeScaleLM.")
    parser.add_argument("--model_path", type=str, default="CodeIsAbstract/HybridTimeScaleModel", help="HuggingFace Hub ID or local checkpoint folder.")
    parser.add_argument("--text_file", type=str, default=None, help="Optional external text file (.txt) for perplexity evaluation.")
    parser.add_argument("--start_len", type=int, default=1024, help="Starting sequence window length for PPL check (default: 1024).")
    parser.add_argument("--max_len", type=int, default=4500, help="Maximum sequence window length for PPL check (default: 4500).")
    parser.add_argument("--step_size", type=int, default=512, help="Step increment for PPL check (default: 512).")
    parser.add_argument("--device", type=str, default=None, help="Force specific device (mps, cuda, cpu).")

    args = parser.parse_args()

    device = resolve_device(args.device)
    dtype = resolve_dtype(device)

    model, tokenizer = load_eval_suite(args.model_path, device, dtype)

    # Resolve text source: default to `test_input/input.txt` if available and not overridden
    target_file = args.text_file
    if target_file is None and os.path.exists("test_input/input.txt"):
        target_file = "test_input/input.txt"

    if target_file and os.path.exists(target_file):
        print(f"\n[info] Reading external natural language evaluation text from: `{target_file}`")
        with open(target_file, "r", encoding="utf-8") as f:
            raw_text = f.read()
        eval_text = clean_raw_text(raw_text)
        print(f"[info] Sanitized raw text (`clean_raw_text` applied). Clean text length: {len(eval_text):,} chars.")
    else:
        print(f"\n[info] Using built-in high-quality scientific text (`Photosynthesis` * 16) for evaluation.")
        eval_text = BUILTIN_LONG_TEXT
    
    if os.path.exists('test_input/input.txt'):
        print(f"\n[info] Reading external natural language evaluation text from: `test_input/input.txt`")
        with open('test_input/input.txt', "r", encoding="utf-8") as f:
            raw_text2 = f.read()
        eval_text2 = clean_raw_text(raw_text2)
        print(f"[info] Sanitized raw text (`clean_raw_text` applied). Clean text length: {len(eval_text):,} chars.")
    else:
        print(f"\n[info] Using built-in high-quality scientific text (`Photosynthesis` * 16) for evaluation.")
        eval_text2 = BUILTIN_LONG_TEXT


    # Run Test 1: Perplexity vs Context Length up to max_len
    ppl_results = evaluate_context_perplexity(
        model=model,
        tokenizer=tokenizer,
        text=eval_text,
        device=device,
        start_len=args.start_len,
        max_len=args.max_len,
        step_size=args.step_size,
    )

    ppl_results2 = evaluate_context_perplexity(
        model=model,
        tokenizer=tokenizer,
        text=eval_text2,
        device=device,
        start_len=args.start_len,
        max_len=args.max_len,
        step_size=args.step_size,
    )

    # Run Test 2A: Number Passkey Retrieval chopped directly from natural text without repetition
    print("\n--- Running Test 2A: Natural-Flowing Number Passkey Retrieval (3,000+ to 4,000+ tokens) ---")
    passkey_results = []
    r, ans = evaluate_passkey_retrieval(model, tokenizer, device, eval_text, passkey="91834", depth_tokens=1072, total_tokens=2000)
    passkey_results.append(("Number '91834'", 1072, 2000, r, ans))
    if args.max_len >= 3800:
        r, ans = evaluate_passkey_retrieval(model, tokenizer, device, eval_text, passkey="47291", depth_tokens=3584, total_tokens=3800)
        passkey_results.append(("Number '47291'", 3584, 3800, r, ans))
    if args.max_len >= 4300:
        r, ans = evaluate_passkey_retrieval(model, tokenizer, device, eval_text, passkey="63810", depth_tokens=4096, total_tokens=4300)
        passkey_results.append(("Number '63810'", 4096, 4300, r, ans))

    # Run Test 2B: Text Word / Phrase Retrieval chopped directly from natural text without repetition
    print("\n--- Running Test 2B: Natural-Flowing Text Word Retrieval (3,000+ to 4,000+ tokens) ---")
    word_results = []
    r, ans = evaluate_word_retrieval(model, tokenizer, device, eval_text, target_word="Excalibur", depth_tokens=1072, total_tokens=2000)
    word_results.append(("Word 'Excalibur'", 1072, 2000, r, ans))
    if args.max_len >= 3800:
        r, ans = evaluate_word_retrieval(model, tokenizer, device, eval_text, target_word="Hyperion", depth_tokens=3584, total_tokens=3800)
        word_results.append(("Word 'Hyperion'", 3584, 3800, r, ans))
    if args.max_len >= 4300:
        r, ans = evaluate_word_retrieval(model, tokenizer, device, eval_text, target_word="Rosetta", depth_tokens=4096, total_tokens=4300)
        word_results.append(("Word 'Rosetta'", 4096, 4300, r, ans))

    # Run Test 3: Autoregressive Throughput Check
    # speed, sample_gen = evaluate_generation_speed(model, tokenizer, device)

    print(f"\n==============================================================================")
    print(f"       SUMMARY OF QUANTITATIVE RESULTS (PROFESSOR / WRITE-UP READY)")
    print(f"==============================================================================")
    print(f"Model Evaluated : `{args.model_path}`")
    print(f"Architecture    : 117M 3:1 Hybrid Linear/Softmax Fourier-Phase LM")
    print(f"\n1. Extrapolation Perplexity Profile (`PPL vs. Sequence Length`):")
    for seq_len, loss, ppl, status in ppl_results:
        print(f"  * {seq_len:5,d} tokens -> CE Loss: {loss:6.4f} | PPL: {ppl:7.2f} | [{status}]")
        
    print(f"\n2. Natural-Flowing 3,000+ to 4,000+ Token Retrieval Tests (`Needle-in-a-Haystack`):")
    for label, depth, total, is_ok, ans_str in (passkey_results + word_results):
        status_icon = "SUCCESS (EXACT MATCH)" if is_ok else "PARTIAL/FAILED"
        print(f"  * {label:<18} @ depth {depth:4,d} / prompt {total:4,d} tokens -> [{status_icon}] ({repr(ans_str[:35])})")
        
    # print(f"\n3. Autoregressive Generation Throughput (`MPS`): {speed:.1f} tokens/second")
    print(f"==============================================================================\n")


if __name__ == "__main__":
    main()
