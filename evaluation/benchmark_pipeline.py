#!/usr/bin/env python3
"""
HybridTimeScaleLM – SLM Benchmarking Pipeline (`benchmark_pipeline.py`)
=====================================================================
Integrates `HybridTimeScaleLM` (`model.py`) with `lm-evaluation-harness` (EleutherAI)
to run standard benchmarks tailored for Small Language Models (SLMs).

Since your custom 3:1 Gated/Linear hybrid architecture differs from standard HuggingFace
Transformer classes, this pipeline defines a clean `LM` / `BaseLM` wrapper class (`CustomHybridEvalLM`)
that handles log-probability evaluations (`loglikelihood`) and text generation cleanly.

Curated SLM Benchmark Suites:
  1. `slm_core`     : ["lambada_openai", "hellaswag", "arc_easy"]
                      (The essential triad: narrative word prediction, commonsense continuation, grade-school reasoning)
  2. `slm_extended` : ["lambada_openai", "hellaswag", "arc_easy", "piqa", "sciq", "winogrande"]
                      (Comprehensive coverage across physics intuition, science QA, and pronoun disambiguation)
  3. `reasoning`    : ["arc_challenge", "gsm8k"]
                      (Advanced reasoning / math generation)
  4. `custom`       : Any comma-separated list via `-t/--tasks` (e.g. `--tasks lambada_openai,hellaswag`)

Usage examples:
    # Quick sanity test on 5 items of lambada and hellaswag (takes ~15 seconds)
    python benchmark_pipeline.py --suite slm_core --limit 5

    # Full evaluation on core SLM benchmarks
    python benchmark_pipeline.py --suite slm_core --batch_size 8

    # Evaluate custom tasks with specific checkpoint subfolder
    python benchmark_pipeline.py --tasks lambada_openai,piqa --subfolder last-checkpoint --batch_size 16
"""


from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Automatically permit Hugging Face dataset loading scripts (like lambada_openai)
os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
try:
    import datasets
    datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
except ImportError:
    pass

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast

# ── Check & Import lm-evaluation-harness ─────────────────────────────
try:
    import lm_eval
    from lm_eval import evaluator, tasks
    # Handle v0.3.x vs v0.4.x+ class inheritance
    try:
        from lm_eval.base import BaseLM as LMBaseClass
        LM_EVAL_VERSION = "0.3.x"
    except ImportError:
        from lm_eval.api.model import LM as LMBaseClass
        LM_EVAL_VERSION = "0.4.x+"
except ImportError:
    print("[Error] `lm-evaluation-harness` (`lm_eval`) is not installed.", file=sys.stderr)
    print("Please install it via: pip install lm-eval", file=sys.stderr)
    sys.exit(1)

# ── Import Custom Architecture ───────────────────────────────────────
from model import AutoConfig, AutoModelForCausalLM, GLOBAL_TOKENIZER_ID, HybridTimeScaleConfig, HybridTimeScaleLM, HybridFourierConfig, HybridFourierLM  # noqa: F401
from huggingface_hub import hf_hub_download

DEFAULT_HF_REPO = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER = GLOBAL_TOKENIZER_ID
DEFAULT_TOKENIZER_SUBFOLDER = "last-checkpoint"

BENCHMARK_SUITES = {
    "slm_core": ["lambada_openai", "hellaswag", "arc_easy"],
    "slm_extended": ["lambada_openai", "hellaswag", "arc_easy", "piqa", "sciq", "winogrande"],
    "reasoning": ["arc_challenge", "gsm8k"],
    "code": ["humaneval", "mbpp"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Custom LM-Eval Wrapper for HybridTimeScaleLM
# ─────────────────────────────────────────────────────────────────────────────

class CustomHybridEvalLM(LMBaseClass):
    """
    Adapter class wrapping `HybridTimeScaleLM` into EleutherAI's `lm_eval` BaseLM / LM API.
    Handles batched log-likelihood scoring (`loglikelihood`, `loglikelihood_rolling`)
    and greedy generation (`generate_until`).
    """

    def __init__(
        self,
        model: HybridTimeScaleLM,
        tokenizer: any,
        batch_size: int = 8,
        max_length: int = 512,
        device: str = "cpu",
    ):
        super().__init__()
        self._model = model
        self._tokenizer = tokenizer
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = torch.device(device) if isinstance(device, str) else device

    @property
    def eot_token_id(self):
        return self._tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return self._device

    def tok_encode(self, string: str, **kwargs) -> list[int]:
        return self._tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens: list[int], **kwargs) -> str:
        return self._tokenizer.decode(tokens, skip_special_tokens=True)

    def loglikelihood(self, requests: list) -> list[tuple[float, bool]]:
        """
        Computes conditional log-likelihood of `continuation` given `context`.
        Required for multiple-choice tasks (HellaSwag, ARC, PIQA, SciQ, Winogrande).
        """
        results = []
        for req in requests:
            if LM_EVAL_VERSION == "0.3.x":
                context, continuation = req[0], req[1]
            else:
                context, continuation = req.args[0], req.args[1]

            ctx_tokens = self.tok_encode(context)
            cont_tokens = self.tok_encode(continuation)
            full_tokens = (ctx_tokens + cont_tokens)[-self.max_length:]
            cont_len = len(cont_tokens)

            if cont_len == 0 or len(full_tokens) < 2:
                results.append((-float("inf"), False))
                continue

            input_ids = torch.tensor([full_tokens], dtype=torch.long, device=self._device)
            with torch.no_grad():
                logits = self._model(input_ids=input_ids).logits  # [1, seq_len, vocab_size]

            # Shift logits to predict next token
            shift_logits = logits[0, :-1, :]
            shift_labels = input_ids[0, 1:]

            # Extract continuation log-probabilities
            cont_logits = shift_logits[-cont_len:, :]
            cont_labels = shift_labels[-cont_len:]

            log_probs = F.log_softmax(cont_logits, dim=-1)
            token_log_probs = log_probs.gather(1, cont_labels.unsqueeze(-1)).squeeze(-1)
            sum_log_prob = token_log_probs.sum().item()
            is_greedy = (cont_logits.argmax(dim=-1) == cont_labels).all().item()

            results.append((sum_log_prob, is_greedy))
        return results

    def loglikelihood_rolling(self, requests: list) -> list[float]:
        """
        Computes total log-likelihood of a sequence using rolling windows.
        Required for perplexity / pure completion tasks (LAMBADA).
        """
        results = []
        for req in requests:
            string = req[0] if LM_EVAL_VERSION == "0.3.x" else req.args[0]
            tokens = self.tok_encode(string)
            if len(tokens) < 2:
                results.append(-float("inf"))
                continue

            # Process in window chunks
            total_log_prob = 0.0
            input_ids = torch.tensor([tokens[:self.max_length]], dtype=torch.long, device=self._device)
            with torch.no_grad():
                logits = self._model(input_ids=input_ids).logits
            shift_logits = logits[0, :-1, :]
            shift_labels = input_ids[0, 1:]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs.gather(1, shift_labels.unsqueeze(-1)).squeeze(-1)
            total_log_prob = token_log_probs.sum().item()
            results.append(total_log_prob)
        return results

    def generate_until(self, requests: list) -> list[str]:
        """
        Greedy autoregressive generation until stop sequence / max tokens.
        Required for generative / code evaluation tasks (GSM8K, HumanEval, MBPP).
        """
        results = []
        for req in requests:
            if LM_EVAL_VERSION == "0.3.x":
                context, gen_kwargs = req[0], req[1]
            else:
                context, gen_kwargs = req.args[0], req.args[1]

            until = gen_kwargs.get("until", [self._tokenizer.eos_token])
            if isinstance(until, str):
                until = [until]
            max_tokens = gen_kwargs.get("max_gen_toks", self.max_gen_toks)

            ctx_tokens = self.tok_encode(context)[-self.max_length:]
            input_ids = torch.tensor([ctx_tokens], dtype=torch.long, device=self._device)

            with torch.no_grad():
                gen_ids = self._model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    eos_token_id=self._tokenizer.eos_token_id,
                    pad_token_id=self._tokenizer.pad_token_id,
                )

            new_tokens = gen_ids[0][len(ctx_tokens):].tolist()
            decoded = self.tok_decode(new_tokens)
            for stop_str in until:
                if stop_str in decoded:
                    decoded = decoded.split(stop_str)[0]
            results.append(decoded.strip())
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Setup
# ─────────────────────────────────────────────────────────────────────────────

def resolve_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_custom_hybrid_model(
    model_path: str,
    subfolder: str | None,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[HybridTimeScaleLM, any]:
    """Loads weights and fast tokenizer."""
    print(f"[pipeline] Loading HybridTimeScaleLM from '{model_path}'" + (f" / {subfolder}" if subfolder else "") + f" onto {device}...")
    t0 = time.perf_counter()

    # Load Tokenizer
    try:
        tok_kwargs = dict(model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
        if subfolder and os.path.exists(os.path.join(str(model_path), str(subfolder))):
            tok_kwargs["subfolder"] = subfolder
        tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kwargs)
        print(f"[pipeline] Loaded fast AutoTokenizer from '{model_path}'")
    except Exception as e:
        print(f"[pipeline] Loading '{model_path}' failed ({e}), falling back to global default '{GLOBAL_TOKENIZER_ID}'...")
        tok_kwargs = dict(model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
        tokenizer = AutoTokenizer.from_pretrained(GLOBAL_TOKENIZER_ID, **tok_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Model
    load_kwargs = dict(torch_dtype=dtype)
    if subfolder:
        load_kwargs["subfolder"] = subfolder

    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    except Exception:
        if not load_kwargs.get("subfolder"):
            print("[pipeline] Weights not found in root, trying subfolder='last-checkpoint'...")
            load_kwargs["subfolder"] = "last-checkpoint"
            model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        else:
            raise

    model = model.to(device)
    model.eval()

    elapsed = time.perf_counter() - t0
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[pipeline] Loaded {param_count/1e6:.1f}M parameters in {elapsed:.2f}s.\n")
    return model, tokenizer

# Backward compatibility alias
load_model_and_tokenizer = load_custom_hybrid_model
HybridTimeScaleLMWrapper = CustomHybridEvalLM


# ─────────────────────────────────────────────────────────────────────
# Main Pipeline Runner
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="HybridTimeScaleLM SLM Benchmarking Pipeline (`benchmark_pipeline.py`)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, default=DEFAULT_HF_REPO, help=f"Model repository path (default: {DEFAULT_HF_REPO})")
    parser.add_argument("--subfolder", type=str, default="last-checkpoint", help="Subfolder inside HF repository (default: 'last-checkpoint').")
    
    suite_group = parser.add_mutually_exclusive_group()
    suite_group.add_argument("--suite", "-s", type=str, choices=list(BENCHMARK_SUITES.keys()), default="slm_core",
                             help="Predefined suite of benchmarks suited for SLMs (default: slm_core)")
    suite_group.add_argument("--tasks", "-t", type=str, default=None,
                             help="Comma-separated list of specific tasks (e.g. 'lambada_openai,hellaswag,piqa')")

    parser.add_argument("--batch_size", "-b", type=int, default=8, help="Batch size for evaluation (default: 8)")
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of items per task for quick sanity testing (e.g. --limit 10)")
    parser.add_argument("--num_fewshot", type=int, default=0, help="Number of few-shot examples (default: 0 for 0-shot SLM evaluation)")
    parser.add_argument("--device", type=str, default=None, help="Device ('mps', 'cuda', 'cpu')")
    parser.add_argument("--output_json", type=str, default="./results/benchmark_results.json", help="Path to save JSON benchmark report (default: benchmark_results.json)")

    args = parser.parse_args()

    # Determine tasks
    if args.tasks:
        task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    else:
        task_list = BENCHMARK_SUITES[args.suite]

    print("╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                     HybridTimeScaleLM SLM Benchmarking Pipeline                    ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝\n")
    print(f"  LM-Eval Version         : {getattr(lm_eval, '__version__', LM_EVAL_VERSION)}")
    print(f"  Target Tasks            : {', '.join(task_list)}")
    print(f"  Evaluation Mode         : {args.num_fewshot}-Shot" + (f" (Quick Test Limit: {args.limit} items/task)" if args.limit else " (Full Benchmark Sweep)"))
    print(f"  Batch Size              : {args.batch_size}")

    device = resolve_device(args.device)
    model, tokenizer = load_custom_hybrid_model(args.model_path, args.subfolder, device)

    # Wrap model into EleutherAI harness BaseLM
    eval_lm = CustomHybridEvalLM(
        model=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        device=device,
        max_length=1024,  # Safe context window for eval
    )

    print(f"\n[pipeline] Launching EleutherAI `lm_eval` evaluation on tasks: {task_list} ...")
    t0 = time.perf_counter()

    eval_kwargs = dict(
        model=eval_lm,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        no_cache=True,
    )
    if args.limit is not None:
        eval_kwargs["limit"] = args.limit

    # Run evaluation
    results = evaluator.simple_evaluate(**eval_kwargs)
    elapsed = time.perf_counter() - t0

    print(f"\n[pipeline] Evaluation completed in {elapsed:.2f}s ({elapsed/60:.2f} min).\n")

    # Display clean table
    if hasattr(evaluator, "make_table"):
        print("┌──────────────────────────────────────────────────────────────────────────────────┐")
        print("│ BENCHMARK SCORE SUMMARY                                                          │")
        print("└──────────────────────────────────────────────────────────────────────────────────┘")
        print(evaluator.make_table(results))
        print("")
    else:
        print("Results:", json.dumps(results.get("results", {}), indent=2))

    # Save complete JSON report
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[pipeline] Full evaluation metrics saved to -> {out_path.absolute()}")


if __name__ == "__main__":
    main()
