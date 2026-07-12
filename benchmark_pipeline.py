#!/usr/bin/env python3
"""
HybridFourierLM – SLM Benchmarking Pipeline (`benchmark_pipeline.py`)
=====================================================================
Integrates `HybridFourierLM` (`model.py`) with `lm-evaluation-harness` (EleutherAI)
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
from model import HybridFourierConfig, HybridFourierLM  # noqa: F401
from transformers import AutoModelForCausalLM
from huggingface_hub import hf_hub_download


DEFAULT_HF_REPO = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER = "CodeIsAbstract/HybridTimeScaleModel"
DEFAULT_TOKENIZER_SUBFOLDER = "last-checkpoint"

BENCHMARK_SUITES = {
    "slm_core": ["lambada_openai", "hellaswag", "arc_easy"],
    "slm_extended": ["lambada_openai", "hellaswag", "arc_easy", "piqa", "sciq", "winogrande"],
    "reasoning": ["arc_challenge", "gsm8k"],
}


# ─────────────────────────────────────────────────────────────────────
# Custom LM-Eval Wrapper for HybridFourierLM
# ─────────────────────────────────────────────────────────────────────

class CustomHybridEvalLM(LMBaseClass):
    """
    Adapter class wrapping `HybridFourierLM` into EleutherAI's `lm_eval` BaseLM / LM API.
    Enables exact scoring across multiple-choice, likelihood, and generative benchmarks.
    """

    def __init__(
        self,
        model: HybridFourierLM,
        tokenizer: any,
        batch_size: int = 1,
        device: str | torch.device = "mps",
        max_length: int = 2048,
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer)
        self._batch_size = int(batch_size)
        self._device = torch.device(device) if isinstance(device, str) else device
        self._max_length = max_length

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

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

    def tok_encode(self, string: str):
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def _model_call(self, inps: torch.Tensor):
        """
        Runs the forward pass on input tensor `[batch, sequence]` and returns logits.
        """
        with torch.no_grad():
            if inps.shape[1] > self.max_length:
                inps = inps[:, -self.max_length:]
            inps = inps.to(self.device)
            outputs = self.model(inps)
            return outputs.logits[:, :, :self.vocab_size]

    def _model_generate(self, context: torch.Tensor, max_length: int, eos_token_id: int | list[int] = None):
        """
        Runs greedy generation for generative tasks like gsm8k.
        """
        if isinstance(eos_token_id, list):
            eos_token_id = eos_token_id[0]
        return self.model.generate(
            context.to(self.device),
            max_length=max_length,
            eos_token_id=eos_token_id,
            do_sample=False,
        )


# ─────────────────────────────────────────────────────────────────────
# Device & Model Loading Helpers
# ─────────────────────────────────────────────────────────────────────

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
) -> tuple[HybridFourierLM, any]:
    """Loads weights and fast tokenizer."""
    print(f"[pipeline] Loading HybridFourierLM from '{model_path}'" + (f" / {subfolder}" if subfolder else "") + f" onto {device}...")
    t0 = time.perf_counter()

    # Load Tokenizer
    try:
        dl_kwargs = dict(repo_id=model_path, filename="tokenizer.json")
        if subfolder:
            dl_kwargs["subfolder"] = subfolder
        try:
            tokenizer_json_path = hf_hub_download(**dl_kwargs)
        except Exception:
            if not subfolder:
                # Try fallback to last-checkpoint subfolder if root has no tokenizer.json
                print("[pipeline] tokenizer.json not found in root, trying subfolder='last-checkpoint'...")
                dl_kwargs["subfolder"] = "last-checkpoint"
                tokenizer_json_path = hf_hub_download(**dl_kwargs)
                subfolder = "last-checkpoint"
            else:
                raise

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
    except Exception:
        tok_kwargs = dict(model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
        if subfolder:
            tok_kwargs["subfolder"] = subfolder
        tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kwargs)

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


# ─────────────────────────────────────────────────────────────────────
# Main Pipeline Runner
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="HybridFourierLM SLM Benchmarking Pipeline (`benchmark_pipeline.py`)",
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
    parser.add_argument("--output_json", type=str, default="benchmark_results.json", help="Path to save JSON benchmark report (default: benchmark_results.json)")

    args = parser.parse_args()

    # Determine tasks
    if args.tasks:
        task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    else:
        task_list = BENCHMARK_SUITES[args.suite]

    print("╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║                     HybridFourierLM SLM Benchmarking Pipeline                    ║")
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
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[pipeline] Full evaluation metrics saved to -> {out_path.absolute()}")


if __name__ == "__main__":
    main()
