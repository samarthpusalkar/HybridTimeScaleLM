

#!/usr/bin/env python3
"""
Extract FineWeb-Edu Evaluation Sample (`extract_fineweb_sample.py`)
====================================================================
Downloads high-quality, continuous educational text samples from Hugging Face's
`HuggingFaceFW/fineweb-edu` (`CC-MAIN-2025-26`) dataset and saves them as clean,
non-repeating natural prose in `test_input/fineweb_sample.txt`.

Why? Because `HybridTimeScaleLM` was pre-trained on FineWeb-Edu, testing sequence length
extrapolation (+50% to +150% out-of-distribution lengths) on this exact educational
distribution gives the cleanest, most authentic professor-grade perplexity curve!
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import os
import sys
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("[error] `datasets` library not found. Please install via: `pip install datasets`")
    sys.exit(1)


def main():
    output_path = Path("test_input/fineweb_sample.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n==========================================================================")
    print(f"      EXTRACTING FINEWEB-EDU EVALUATION SAMPLE (`CC-MAIN-2025-26`)")
    print(f"==========================================================================")
    print(f"[*] Streaming text samples from `HuggingFaceFW/fineweb-edu`...")

    try:
        # Stream from FineWeb-Edu CC-MAIN-2025-26 without downloading the whole massive split
        dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="CC-MAIN-2025-26", split="train", streaming=True)
    except Exception as e:
        print(f"[warning] Could not stream `CC-MAIN-2025-26` ({e}). Trying default HuggingFace fallback split...")
        dataset = load_dataset("HuggingFaceFW/fineweb", name="CC-MAIN-2025-26", split="train", streaming=True)

    collected_text = []
    total_words = 0
    target_words = 25000  # ~32,000+ tokens (enough to test 5,120+ token extrapolation without repetition)

    print(f"[*] Gathering continuous educational prose (Target: {target_words:,} words)...")

    for i, item in enumerate(dataset):
        text = item.get("text", "").strip()
        # Filter for clean, substantial educational articles (>300 words without code/tables)
        words = text.split()
        if len(words) < 300 or "```" in text or "|" in text[:200]:
            continue
        
        collected_text.append(text)
        total_words += len(words)
        
        if total_words >= target_words:
            break
        if len(collected_text) >= 60:
            break

    joined_sample = "\n\n---\n\n".join(collected_text)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(joined_sample)

    print(f"[*] Successfully saved {len(collected_text)} clean educational articles ({total_words:,} words / ~{int(total_words*1.3):,} tokens)!")
    print(f"[*] Saved exact pre-training distribution file to: `{output_path}`")
    print(f"\n💡 Run verification right now using:")
    print(f"    python evaluate_metrics.py --text_file test_input/fineweb_sample.txt --start_len 1024 --max_len 4096 --step_size 1024")
    print(f"==========================================================================\n")


if __name__ == "__main__":
    main()
