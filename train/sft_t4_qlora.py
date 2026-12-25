"""Stage 0: Single Tesla T4 (16GB, Turing sm_75) 4-bit QLoRA SFT script for Ling-3.0-tiny.

WARNING (verified L4 A/B probe): `bitsandbytes` 4-bit NF4 quantization degrades the
128-expert MoE in `Ling-3.0-tiny` (`Fallback% = 88.89%`, `0%` recall even when excluding
router/MLA projections). On L4 (23GB), A100, or RTX 5090, use pure BF16 `eager` LoRA
(`train/run_a100_closed_loop.py` without `--load-in-4bit`, or `train/sft_5090_zero3.py`)
instead — pure BF16 `eager` (`r=16`) peaks at 20.7GB at 4K on L4 and runs 2.1x faster.

T4-specific safeguards baked in:
- Uses fp16 (Turing sm_75 has no native BF16 tensor cores) + 4-bit NF4 double-quantization.
- Uses `attn_implementation="eager"` (avoids upstream `modeling_bailing_moe_v3.py` `sdpa` bidirectional causal-mask leak; FlashAttention-2 requires Ampere sm_80+).
- Uses `AssistantOnlyLossTrainer` + gradient checkpointing + paged_adamw_8bit.
- Dynamically targets KDA/MLA/expert layers while keeping MoE router gates frozen.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import Dataset
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import (
    BitsAndBytesConfig,
    TrainingArguments,
)

from train.common import (
    AssistantOnlyLossTrainer,
    build_lora_config,
    check_causal_mask_integrity,
    freeze_moe_routers,
    load_jsonl,
    load_ling_model_and_tokenizer,
    pad_collate_fn,
    tokenize_assistant_only_example,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: T4 16GB 4-bit QLoRA SFT for Ling-Compress.")
    parser.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/splits/train_t4.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/processed/splits/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ling3-compress-t4-qlora"))
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # T4 Turing sm_75 requires fp16
    )

    model, tokenizer = load_ling_model_and_tokenizer(
        args.model_id,
        quantization_config=bnb_config,
        attn_implementation="eager",
        device_map="auto",
    )
    causal_check = check_causal_mask_integrity(model, tokenizer)
    print(f"Causal integrity check: {causal_check}", flush=True)
    if not causal_check["is_causal"]:
        raise RuntimeError(f"CAUSAL MASK LEAK DETECTED: {causal_check}")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg, target_modules, target_params = build_lora_config(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        include_fused_experts=False,  # 4-bit k-bit training focuses cleanly on Linear4bit layers
    )
    model = get_peft_model(model, lora_cfg)
    frozen_routers = freeze_moe_routers(model)
    print(f"LoRA target_modules: {target_modules} | fused_params: {target_params} | frozen_routers: {frozen_routers}")
    model.print_trainable_parameters()

    train_raw = load_jsonl(args.train_file)
    eval_raw = load_jsonl(args.eval_file) if args.eval_file.exists() else []

    train_tokenized = []
    dropped_train = 0
    for rec in train_raw:
        ex = tokenize_assistant_only_example(
            tokenizer,
            rec["messages"],
            max_seq_length=args.max_seq_length,
            enable_thinking=False,
            drop_if_truncated=True,
        )
        if ex is None:
            dropped_train += 1
        else:
            train_tokenized.append(ex)
    print(f"Tokenized train: kept={len(train_tokenized)}, dropped_overlength={dropped_train}")
    train_ds = Dataset.from_list(train_tokenized)

    eval_tokenized = []
    dropped_eval = 0
    for rec in eval_raw:
        ex = tokenize_assistant_only_example(
            tokenizer,
            rec["messages"],
            max_seq_length=args.max_seq_length,
            enable_thinking=False,
            drop_if_truncated=True,
        )
        if ex is None:
            dropped_eval += 1
        else:
            eval_tokenized.append(ex)
    if eval_raw:
        print(f"Tokenized val: kept={len(eval_tokenized)}, dropped_overlength={dropped_eval}")
    eval_ds = Dataset.from_list(eval_tokenized) if eval_tokenized else None

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        prediction_loss_only=True,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = AssistantOnlyLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=pad_collate_fn(tokenizer.pad_token_id),
    )

    trainer.train()
    model.save_pretrained(args.output_dir / "final_adapter")
    tokenizer.save_pretrained(args.output_dir / "final_adapter")
    print(f"Saved T4 QLoRA adapter to {args.output_dir / 'final_adapter'}")


if __name__ == "__main__":
    main()
