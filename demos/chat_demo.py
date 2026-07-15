#!/usr/bin/env python3
"""
HybridTimeScaleLM – Interactive Multi-Turn Chat Harness (`chat_demo.py`)
=============================================================================
A complete, interactive terminal chat demo & harness for testing your
instruction-tuned `HybridTimeScaleLM` model.

Features:
  1. Multi-Turn History Management: Automatically formats conversational turns using
     standard `tokenizer.apply_chat_template()` without manual string formatting.
  2. Automatic M1 / MPS Acceleration: Auto-configures Apple Silicon unified
     memory and precision (`float32` on MPS, `bfloat16`/`float16` on CUDA).
  3. Interactive Commands: Support for `/clear`, `/history`, `/temp`, & `/quit`.
  4. Real-Time Performance Metrics: Reports exact generation speed (`tokens/sec`).

Usage:
    # 1. Chat with your locally trained checkpoint:
    python chat_demo.py --model_path checkpoints/chat_tuned_model

    # 2. Chat directly with a HuggingFace Hub checkpoint:
    python chat_demo.py --model_path CodeIsAbstract/HybridTimeScaleModel-Instruct-Tuned-0.1B

    # 3. Chat with the base checkpoint:
    python chat_demo.py --model_path CodeIsAbstract/HybridTimeScaleModel --subfolder last-checkpoint
"""


import argparse
import os
import sys
import time
from typing import Dict, List, Optional

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast, StoppingCriteria, StoppingCriteriaList, TextStreamer

# Ensure PyTorch utilizes M1 MPS unified memory without premature OS limits
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Import our registered architecture from model.py
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model import AutoConfig, AutoModelForCausalLM, GLOBAL_TOKENIZER_ID, HybridTimeScaleConfig, HybridTimeScaleLM, HybridFourierConfig, HybridFourierLM  # noqa: F401

DEFAULT_LOCAL_CHECKPOINT = "checkpoints/specialist_l40s_tuned"
DEFAULT_HUB_CHECKPOINT = "CodeIsAbstract/HybridTimeScaleModel-Specialist2-0.1B"
DEFAULT_TOKENIZER_PATH = GLOBAL_TOKENIZER_ID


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
# Real-Time Clean Token Streamer
# ─────────────────────────────────────────────────────────────────────────────

class RealtimeChatStreamer(TextStreamer):
    """
    Streams generated tokens character-by-character to stdout while intercepting
    and stripping conversational stop strings (`</s>`, `[INST]`, `User >`) on the fly.
    """
    def __init__(self, tokenizer, stop_strings: Optional[List[str]] = None, **kwargs):
        super().__init__(tokenizer, **kwargs)
        self.stop_strings = stop_strings or ["</s>", "[INST]", "User >", "User:", "<|endoftext|>"]
        self.buffer = ""
        self.stopped = False

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if self.stopped:
            return
        self.buffer += text
        for stop_str in self.stop_strings:
            if stop_str in self.buffer:
                clean_chunk = self.buffer.split(stop_str)[0]
                if clean_chunk:
                    print(clean_chunk, end="", flush=True)
                self.stopped = True
                self.buffer = ""
                return
        # If buffer could be a partial prefix of a stop string, hold it; otherwise flush
        is_prefix = any(stop_str.startswith(self.buffer) for stop_str in self.stop_strings)
        if not is_prefix:
            print(self.buffer, end="", flush=True)
            self.buffer = ""

    def end(self):
        if not self.stopped and self.buffer:
            for stop_str in self.stop_strings:
                if stop_str in self.buffer:
                    self.buffer = self.buffer.split(stop_str)[0]
            if self.buffer.strip():
                print(self.buffer, end="", flush=True)
            self.buffer = ""
        super().end()


# ─────────────────────────────────────────────────────────────────────────────
# Chat Template / Demarcator Formatting
# ─────────────────────────────────────────────────────────────────────────────

class ChatHarness:
    """
    Manages multi-turn conversation memory and formats turn lists into prompt strings
    using standard `tokenizer.apply_chat_template(messages, tokenize=False)`.
    """

    def __init__(self, tokenizer, max_history_turns: int = 5):
        self.tokenizer = tokenizer
        self.max_history_turns = max_history_turns
        self.messages: List[Dict[str, str]] = []

    def clear(self):
        """Reset conversation memory."""
        self.messages = []

    def add_user_message(self, content: str):
        self.messages.append({"role": "user", "content": content.strip()})
        # Prune old turns if history gets too long to keep inference fast
        if len(self.messages) > self.max_history_turns * 2:
            self.messages = self.messages[-self.max_history_turns * 2:]

    def add_assistant_message(self, content: str):
        self.messages.append({"role": "assistant", "content": content.strip()})

    def get_formatted_prompt(self) -> str:
        """
        Formats all stored turns into exact prompt string using standard
        `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`.
        """
        return self.tokenizer.apply_chat_template(
            self.messages,
            tokenize=False,
            add_generation_prompt=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Interactive CLI Loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="HybridTimeScaleLM Interactive Chat Demo Harness")
    p.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to local checkpoint directory or HuggingFace Hub repo.",
    )
    p.add_argument("--subfolder", type=str, default=None, help="Subfolder inside HF repo if applicable.")
    p.add_argument("--max_new_tokens", type=int, default=256, help="Max tokens per response (Default: 256).")
    p.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (Default: 0.7).")
    p.add_argument("--top_p", type=float, default=0.9, help="Top-P nucleus sampling (Default: 0.9).")
    p.add_argument("--rep_penalty", type=float, default=1.15, help="Repetition penalty (Default: 1.15).")
    p.add_argument("--stream", action="store_true", default=True, help="Enable real-time token streaming to stdout (Default: True).")
    p.add_argument("--no-stream", dest="stream", action="store_false", help="Disable real-time token streaming.")
    args = p.parse_args()

    # Determine default model path if not passed
    if args.model_path is None:
        if os.path.exists(DEFAULT_LOCAL_CHECKPOINT):
            model_path = DEFAULT_LOCAL_CHECKPOINT
            print(f"[*] Detected local trained checkpoint: '{model_path}'")
        else:
            model_path = DEFAULT_HUB_CHECKPOINT
            print(f"[*] No local checkpoint found. Using Specialist Hub model: '{model_path}'")
    else:
        model_path = args.model_path

    # Device & Dtype selection
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float32  # Safest on Apple AMX to prevent 16-bit exponent overflow
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    print("╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║            HybridTimeScaleLM – Interactive Chat Demo Harness (`chat_demo.py`)      ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝")
    print(f"  Model Path          : {model_path}")
    print(f"  Device / Precision  : {device.type.upper()} / {dtype}")
    print(f"  Sampling Settings   : Temperature={args.temperature} | Top-P={args.top_p} | RepPenalty={args.rep_penalty}")
    print("─────────────────────────────────────────────────────────────────────────────")

    # 1. Load Tokenizer
    print(f"[*] Loading tokenizer...")
    tok_path = model_path if os.path.exists(model_path) else DEFAULT_TOKENIZER_PATH
    tok_subfolder = args.subfolder if not os.path.exists(model_path) else None
    tokenizer = load_robust_tokenizer(tok_path, subfolder=tok_subfolder)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"  [Tokenizer Loaded] Vocab size: {len(tokenizer):,}")

    # 2. Load Model
    print(f"[*] Loading model weights from '{model_path}'...")
    load_kwargs = dict(torch_dtype=dtype, trust_remote_code=False)
    if args.subfolder and not os.path.exists(model_path):
        load_kwargs["subfolder"] = args.subfolder

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.to(device)
    model.eval()
    print("  [Model Ready] HybridTimeScaleLM loaded successfully onto device!\n")

    harness = ChatHarness(tokenizer, max_history_turns=5)

    print("╔══════════════════════════════════════════════════════════════════════════════════╗")
    print("║  INTERACTIVE REPL COMMANDS:                                                      ║")
    print("║    /clear    -> Clear conversation history and start fresh                       ║")
    print("║    /history  -> View the exact demarcated prompt string sent to the model        ║")
    print("║    /temp X   -> Change sampling temperature on the fly (e.g. `/temp 0.2`)        ║")
    print("║    /quit     -> Exit the harness cleanly                                         ║")
    print("╚══════════════════════════════════════════════════════════════════════════════════╝\n")

    while True:
        try:
            user_input = input("User > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n[!] Exiting chat harness. Goodbye!")
            break

        if not user_input:
            continue

        # Handle slash commands
        if user_input.lower() in ["/quit", "/exit"]:
            print("\nExiting chat harness. Goodbye!")
            break
        elif user_input.lower() in ["/clear", "/reset"]:
            harness.clear()
            print("[*] Conversation history cleared. Starting fresh session!\n")
            continue
        elif user_input.lower() == "/history":
            print("\n--- [Current Demarcated Prompt History] ---")
            print(harness.get_formatted_prompt())
            print("-------------------------------------------\n")
            continue
        elif user_input.lower().startswith("/temp "):
            try:
                new_temp = float(user_input.split()[1])
                args.temperature = new_temp
                print(f"[*] Temperature updated to: {args.temperature}\n")
            except ValueError:
                print("[!] Invalid temperature value. Example: `/temp 0.5`\n")
            continue

        # Add user question to harness memory
        harness.add_user_message(user_input)
        formatted_prompt = harness.get_formatted_prompt()

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # Create robust stopping criteria for chat demarcators
        stop_ids_list = [
            [tokenizer.eos_token_id],
            tokenizer.encode("</s>", add_special_tokens=False),
            tokenizer.encode("[INST]", add_special_tokens=False),
            tokenizer.encode("\n\nUser", add_special_tokens=False),
        ]
        stop_ids_list = [s for s in stop_ids_list if s and len(s) > 0]

        class ChatStoppingCriteria(StoppingCriteria):
            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
                for stop_ids in stop_ids_list:
                    if input_ids.shape[1] >= len(stop_ids):
                        if input_ids[0, -len(stop_ids):].tolist() == stop_ids:
                            return True
                return False

        print("Assistant > ", end="", flush=True)
        start_time = time.perf_counter()

        streamer = RealtimeChatStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True) if args.stream else None

        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=(args.temperature > 0.0),
                temperature=max(args.temperature, 1e-4),
                top_p=args.top_p,
                repetition_penalty=args.rep_penalty,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                stopping_criteria=StoppingCriteriaList([ChatStoppingCriteria()]),
                streamer=streamer,
            )

        elapsed = time.perf_counter() - start_time
        new_tokens = generated[0][input_ids.shape[1]:]
        raw_decoded = tokenizer.decode(new_tokens, skip_special_tokens=False)

        # Clean up any trailing demarcators or prompt artifacts
        response_text = raw_decoded
        for stop_str in ["</s>", "[INST]", "User >", "User:", "<|endoftext|>"]:
            if stop_str in response_text:
                response_text = response_text.split(stop_str)[0]
        response_text = response_text.strip()

        # Print response if not streamed, and print performance stats
        if not args.stream:
            print(f"{response_text}")
        speed = len(new_tokens) / max(elapsed, 1e-4)
        print(f"\n  [⚡ Stats: {len(new_tokens)} tokens in {elapsed:.2f}s | {speed:.1f} tok/sec]\n")

        # Save assistant answer back to memory
        harness.add_assistant_message(response_text)


if __name__ == "__main__":
    main()
