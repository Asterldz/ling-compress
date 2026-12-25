"""Stage 2: 2x RTX 5090 GRPO (RLVR) optimizing Recall vs Compression Ratio Pareto frontier.

Recommended 2-GPU layout (64 GB total):
  - GPU 0 (32 GB): `CUDA_VISIBLE_DEVICES=0 trl vllm-serve --model <sft-merged> --max-model-len 16384`
  - GPU 1 (32 GB): `CUDA_VISIBLE_DEVICES=1 python train/grpo_5090.py --model-id <sft-merged>`

With LoRA enabled, TRL reuses the base model via `disable_adapter()` for reference logprobs,
requiring ZERO extra VRAM for a separate reference copy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from ling_compress.rewards import grpo_reward_func
from train.common import (
    apply_ling_chat_template,
    build_lora_config,
    check_causal_mask_integrity,
    freeze_moe_routers,
    load_jsonl,
    load_ling_model_and_tokenizer,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: 2x5090 GRPO with verifiable pointer rewards.")
    parser.add_argument("--model-id", type=str, required=True, help="Merged Stage-1 SFT checkpoint path.")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/splits/train_grpo.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ling3-compress-5090-grpo"))
    parser.add_argument("--vllm-server-host", type=str, default="127.0.0.1")
    parser.add_argument("--vllm-server-port", type=int, default=8000)
    parser.add_argument("--max-prompt-length", type=int, default=12288)
    parser.add_argument("--max-completion-length", type=int, default=320)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    base_model, tokenizer = load_ling_model_and_tokenizer(
        args.model_id,
        dtype=torch.bfloat16,
        device_map=None,
        attn_implementation="eager",
    )
    causal_check = check_causal_mask_integrity(base_model, tokenizer)
    print(f"Causal integrity check: {causal_check}", flush=True)
    if not causal_check["is_causal"]:
        raise RuntimeError(f"CAUSAL MASK LEAK DETECTED: {causal_check}")
    base_model.config.use_cache = False

    raw_records = load_jsonl(args.train_file)
    grpo_rows = []
    for rec in raw_records:
        prompt_str = apply_ling_chat_template(
            tokenizer,
            rec["messages"][:-1],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        grpo_rows.append(
            {
                "prompt": prompt_str,
                "valid_block_ids": rec["valid_block_ids"],
                "gold_blocks": rec["gold_blocks"],
                "is_negative": bool(rec["is_negative"]),
            }
        )
    train_ds = Dataset.from_list(grpo_rows)

    lora_cfg, target_modules, target_params = build_lora_config(
        base_model,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.0,
        include_fused_experts=False,
    )
    print(f"GRPO LoRA target_modules: {target_modules} | fused_params: {target_params}")

    grpo_args = GRPOConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        beta=args.beta,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=0.7,
        top_p=0.95,
        use_vllm=True,
        vllm_mode="server",
        vllm_server_host=args.vllm_server_host,
        vllm_server_port=args.vllm_server_port,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=base_model,
        args=grpo_args,
        processing_class=tokenizer,
        train_dataset=train_ds,
        reward_funcs=[grpo_reward_func],
        peft_config=lora_cfg,
    )
    freeze_moe_routers(trainer.model)

    trainer.train()
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(args.output_dir / "final_adapter")
    print(f"Saved GRPO adapter to {args.output_dir / 'final_adapter'}")


if __name__ == "__main__":
    main()
