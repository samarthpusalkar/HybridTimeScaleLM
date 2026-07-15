#!/usr/bin/env python3
"""
Checklist for Testing the Base Model Baseline (`CodeIsAbstract/HybridTimeScaleModel`)

Follows the exact 5-step verification checklist:
1. Initialize the Base Model & Tokenizer
2. Format the Prompt into the exact chat template (`add_generation_prompt=True`)
3. Run Greedy Inference (`do_sample=False`)
4. Isolate the Generation (`generated[0][prompt_len:]`)
5. Inspect the Boundary (`skip_special_tokens=False` vs `True`)
"""


import argparse
import time
import torch
from transformers import AutoTokenizer
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model import AutoModelForCausalLM
from train_specialist import load_specialist_tokenizer, SPECIALIST_SYSTEM_PROMPTS


def run_baseline_checklist(
    model_path: str = "CodeIsAbstract/HybridTimeScaleModel",
    max_new_tokens: int = 48,
    do_sample: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 50,
    repetition_penalty: float = 1.1,
):
    print("==============================================================================")
    mode_str = f"SAMPLING (do_sample=True, temp={temperature}, top_p={top_p}, top_k={top_k})" if do_sample else "GREEDY (do_sample=False)"
    print(f"       CHECKLIST FOR TESTING THE BASE MODEL BASELINE [{mode_str}]")
    print("==============================================================================")

    # Step 1: Initialize the Base Model & Tokenizer
    print(f"\n[Step 1] Initializing Base Model (`{model_path}`) & Specialist Tokenizer...")
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_specialist_tokenizer()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print(f"  -> Model & Tokenizer loaded on {device.type.upper()}. Vocab size: {len(tokenizer):,}")

    test_cases = [
        (
            "RAG_SQUAD (Reading Comprehension Baseline)",
            SPECIALIST_SYSTEM_PROMPTS["rag_squad"],
            "Context: Spider-Man is a fictional comic book superhero created by writer-editor Stan Lee and artist-co-plotter Steve Ditko in 1962.\n\nQuestion: Who created Spider-Man?"
        ),
        (
            "JSON_ROUTER (Strict Data Router Baseline)",
            SPECIALIST_SYSTEM_PROMPTS["json_router"],
            "Classify this query: \"My iOS app keeps crashing when I try to upload a profile picture.\""
        ),
        (
            "TONE_CORRECTOR (Grammar & Tone Rewriter Baseline)",
            SPECIALIST_SYSTEM_PROMPTS["tone_corrector"],
            "Rewrite professionally: \"hey boss running late today traffic is crazy on the highway\""
        )
    ]

    for idx, (name, sys_prompt, user_query) in enumerate(test_cases, 1):
        print(f"\n──────────────────────────────────────────────────────────────────────────────")
        print(f"[Test {idx}: {name}]")
        print(f"──────────────────────────────────────────────────────────────────────────────")

        # Step 2: Format the Prompt into exact chat template
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_query}
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(device)

        prompt_len = inputs["input_ids"].shape[1]
        prompt_decoded = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False)
        print(f"  [Step 2: Prompt Format] Encoded prompt length: {prompt_len} tokens")
        print(f"  Prompt Tail (Last 25 chars): {repr(prompt_decoded[-25:])}")

        # Step 3: Run Inference (Greedy or Sampling)
        gen_kwargs = dict(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            gen_kwargs["top_k"] = top_k

        start_time = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(**gen_kwargs)
        elapsed = time.perf_counter() - start_time

        # Step 4: Isolate the Generation (slice out new tokens only)
        new_tokens = generated[0][prompt_len:]

        # Step 5: Inspect the Boundary (keep special tokens visible)
        raw_decoded_with_special = tokenizer.decode(new_tokens, skip_special_tokens=False)
        clean_decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)

        print(f"  [Step 3 & 4: Generation Output] Generated {len(new_tokens)} new tokens in {elapsed:.2f}s ({len(new_tokens)/max(elapsed,1e-4):.1f} tok/sec)")
        print(f"  [Step 5: Boundary Inspection (`skip_special_tokens=False`)]:")
        print(f"    -> Raw Decoded (Exact representation): {repr(raw_decoded_with_special)}")
        print(f"    -> Clean Decoded String              : {repr(clean_decoded)}")


def main():
    parser = argparse.ArgumentParser(description="Test baseline behavior of HybridTimeScaleLM across specialist tasks.")
    parser.add_argument("--model_path", type=str, default="CodeIsAbstract/HybridTimeScaleModel", help="Base model repository or local checkpoint path.")
    parser.add_argument("--max_new_tokens", type=int, default=48, help="Maximum number of new tokens to generate.")
    parser.add_argument("--greedy", action="store_true", help="Use deterministic greedy decoding (`do_sample=False`).")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (Default: 0.8).")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p nucleus sampling cutoff (Default: 0.95).")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling cutoff (Default: 50).")
    parser.add_argument("--repetition_penalty", type=float, default=1.1, help="Repetition penalty (Default: 1.1).")

    args = parser.parse_args()
    do_sample = not args.greedy

    run_baseline_checklist(
        model_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        do_sample=do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )


if __name__ == "__main__":
    main()
