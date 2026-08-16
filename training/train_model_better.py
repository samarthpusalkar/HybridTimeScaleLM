import os
import time
import argparse
import warnings
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    DataCollatorForLanguageModeling, 
    Trainer, 
    TrainingArguments,
    AutoConfig,
    AutoModelForCausalLM
)

warnings.filterwarnings("ignore")
os.environ["WANDB_DISABLED"] = "true"

BASE_PATH_STORAGE = '.'
OUTPUT_PATH = os.path.join(BASE_PATH_STORAGE, "Hybrid_Checkpoints")
os.makedirs(OUTPUT_PATH, exist_ok=True)
GLOBAL_TOKENIZER_ID = "mistralai/Mistral-7B-v0.3"

# =============================================================================
# DATA PIPELINE
# =============================================================================

def get_datasets(seq_length=512, tokenizer_id=GLOBAL_TOKENIZER_ID):
    print("Streaming FineWeb-Edu CC-MAIN-2025-08 dataset from HuggingFace...")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="CC-MAIN-2025-08", split="train", streaming=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, model_max_length=int(1e9), use_fast=True, add_prefix_space=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_and_group(examples):
        tokenized = tokenizer(examples["text"], add_special_tokens=False)
        concatenated_ids = []
        for ids in tokenized["input_ids"]:
            concatenated_ids.extend(ids + [tokenizer.eos_token_id])

        total_length = len(concatenated_ids)
        total_length = (total_length // seq_length) * seq_length
        if total_length == 0:
            return {"input_ids": [], "labels": [], "attention_mask": []}

        result_ids = [concatenated_ids[i : i + seq_length] for i in range(0, total_length, seq_length)]
        attention_masks = [[1] * seq_length for _ in range(len(result_ids))]

        return {
            "input_ids": result_ids,
            "labels": result_ids.copy(),
            "attention_mask": attention_masks,
        }

    columns_to_remove = ["text", "id", "dump", "url", "date", "file_path", "language", "language_score", "token_count", "score", "int_score"]

    train_dataset = ds.map(tokenize_and_group, batched=True, remove_columns=columns_to_remove)
    
    val_dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-100BT", split="train", streaming=True)
    columns_to_remove = list(set(columns_to_remove).intersection(set(list(list(val_dataset.take(1))[0].keys()))))
    val_dataset = list(val_dataset.take(1000).map(tokenize_and_group, batched=True, remove_columns=columns_to_remove))

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    return train_dataset, val_dataset, collator, tokenizer


# =============================================================================
# DEVICE & DTYPE UTILS
# =============================================================================

def resolve_device() -> torch.device:
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

def resolve_dtype(device: torch.device) -> torch.dtype:
    if device.type == "mps": return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


# =============================================================================
# MAIN TRAINING LOGIC
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Clean Training Script for HybridTimeScaleLM")
    
    # --- Model Loading / Architecture Args ---
    parser.add_argument("--architecture_repo", type=str, default="CodeIsAbstract/HybridTimeScale", help="HF Repo with the model.py architecture")
    parser.add_argument("--weights_repo", type=str, default=None, help="If provided, loads weights from this repo (Continuous Training). If None, initializes from scratch (Pre-training).")
    
    # --- Scaling Args (Only used if pre-training from scratch) ---
    parser.add_argument("--scale_num_layers", type=int, default=12, help="Used for pre-training from scratch")
    parser.add_argument("--scale_latent_dim", type=int, default=768, help="Used for pre-training from scratch")
    
    # --- Training Args ---
    parser.add_argument("--resume_from_checkpoint", action="store_true", help="Resume from local output_dir checkpoint")
    parser.add_argument("--seq_len", type=int, default=8192)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--grad_acc_steps", type=int, default=8)
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=9)
    parser.add_argument("--hub_model_id", type=str, default="CodeIsAbstract/HybridTimeScaleModel_conti2", help="Where to push checkpoints")
    
    flags, _ = parser.parse_known_args()
    
    device = resolve_device()
    dtype = resolve_dtype(device)
    print(f"\n--- Initializing Training on {device.type.upper()} ({dtype}) ---")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 1. Datasets & Tokenizer
    train_ds, val_ds, collator, tokenizer = get_datasets(seq_length=flags.seq_len)

    # 2. Model Initialization (Branch: Scratch vs Continued)
    t0 = time.perf_counter()
    if flags.weights_repo:
        print(f"\n[CONTINUOUS TRAINING] Loading weights from: {flags.weights_repo}")
        # HuggingFace will automatically use auto_map in the weights repo's config to load the architecture
        model = AutoModelForCausalLM.from_pretrained(
            flags.weights_repo, 
            trust_remote_code=True,
            torch_dtype=dtype
        )
    else:
        print(f"\n[PRE-TRAINING] Initializing from scratch using architecture: {flags.architecture_repo}")
        config = AutoConfig.from_pretrained(
            flags.architecture_repo,
            trust_remote_code=True,
            num_layers=flags.scale_num_layers,
            latent_dim=flags.scale_latent_dim
        )
        
        # Mandatory regeneration of layer_types due to HF setattr behavior
        config.layer_types = [
            "softmax" if (i % 4 == 3) else "linear"
            for i in range(config.num_layers)
        ]
        
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        model.to(dtype) # Ensure randomly initialized model uses correct dtype

    model = model.to(device)
    model.tie_weights()
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model initialized in {time.perf_counter()-t0:.2f}s with {param_count:,} parameters.")

    # 3. Trainer Setup
    training_args = TrainingArguments(
        output_dir=OUTPUT_PATH,
        max_steps=flags.max_steps,
        per_device_train_batch_size=flags.batch_size, 
        per_device_eval_batch_size=flags.batch_size,   
        gradient_accumulation_steps=flags.grad_acc_steps,
        gradient_checkpointing=False, # Set to True to save memory
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        torch_compile=True if torch.cuda.is_available() else False,              
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        tf32=True if torch.cuda.is_available() else False,                       
        learning_rate=flags.learning_rate,
        weight_decay=0.01,
        lr_scheduler_type="constant_with_warmup",      
        warmup_steps=10,
        max_grad_norm=1.0,
        
        eval_strategy="steps",
        eval_steps=50,
        eval_accumulation_steps=1,
        logging_steps=5, 
        save_strategy="steps",
        save_steps=200,   
        save_total_limit=2,
        
        push_to_hub=True,
        hub_strategy="checkpoint",         
        hub_private_repo=False,
        hub_model_id=flags.hub_model_id,
        
        report_to="none",
        dataloader_num_workers=4 if torch.cuda.is_available() else 0,
        ddp_find_unused_parameters=False,
        ignore_data_skip=True,
    )
    
    trainer = Trainer(
        model=model, 
        args=training_args, 
        train_dataset=train_ds, 
        eval_dataset=val_ds, 
        data_collator=collator,
    )
    
    # 4. Run Training
    print("\nStarting training loop...")
    trainer.train(resume_from_checkpoint=flags.resume_from_checkpoint)
     
    final_path = os.path.join(OUTPUT_PATH, "best_model_streaming_cont")
    trainer.save_model(final_path)
    print("Training complete and final model saved!")

if __name__ == "__main__":
    main()
