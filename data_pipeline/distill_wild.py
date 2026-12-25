"""Distill the 30% wild Agent trajectory split using a strong Teacher LLM + Rejection Sampling.

Input JSONL schema (one raw wild Agent tool observation per line):
    {"id": "...", "query": "...", "raw_text": "...", "modality": "auto", "gold_answer": "..."}

Can point at either:
- Local 2x5090 vLLM server hosting an open-weights Teacher (e.g., Qwen2.5-72B / DeepSeek-R1-Distill)
- Any OpenAI-compatible external API (e.g., DeepSeek-V3 / Claude / GPT)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openai import OpenAI

from ling_compress.chunkers import (
    Modality,
    chunk_document,
    detect_modality,
    estimate_tokens,
)
from ling_compress.prompts import build_messages
from ling_compress.schema import parse_compressor_output, reconstruct_context


def _verify_with_judge(
    judge_client: OpenAI,
    judge_model: str,
    query: str,
    compressed_text: str,
    gold_answer: str,
) -> bool:
    """Rejection sampling check: verify compressed context still preserves gold_answer."""
    prompt = (
        "判断下面的【压缩后上下文】是否保留了足以得出【标准答案】的关键证据。\n"
        "只回答 YES 或 NO。\n\n"
        f"【任务】\n{query}\n\n"
        f"【标准答案】\n{gold_answer}\n\n"
        f"【压缩后上下文】\n{compressed_text}\n"
    )
    resp = judge_client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=8,
    )
    verdict = (resp.choices[0].message.content or "").strip().upper()
    return verdict.startswith("YES")


def distill_file(
    input_path: Path,
    output_path: Path,
    teacher_base_url: str,
    teacher_model: str,
    teacher_api_key: str,
    min_compression_ratio: float = 3.0,
    verify_with_judge: bool = False,
) -> dict[str, int]:
    client = OpenAI(base_url=teacher_base_url, api_key=teacher_api_key)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {"total": 0, "kept": 0, "invalid_schema": 0, "low_compression": 0, "failed_judge": 0}

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            stats["total"] += 1
            raw_rec: dict[str, Any] = json.loads(line)
            query = raw_rec["query"]
            raw_text = raw_rec["raw_text"]
            mod_raw = raw_rec.get("modality", "auto")
            modality: Modality = detect_modality(raw_text) if mod_raw == "auto" else mod_raw

            blocks = chunk_document(raw_text, modality=modality)
            valid_ids = [b.block_id for b in blocks]
            messages = build_messages(query=query, blocks=blocks, modality=modality)

            resp = client.chat.completions.create(
                model=teacher_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0.0,
                max_tokens=512,
            )
            teacher_reply = (resp.choices[0].message.content or "").strip()
            parsed = parse_compressor_output(teacher_reply, valid_block_ids=valid_ids)

            if not parsed.is_schema_valid or parsed.output is None or parsed.out_of_bounds_ids:
                stats["invalid_schema"] += 1
                continue

            reconstructed, comp_stats = reconstruct_context(blocks, parsed.output)
            if parsed.output.relevance != "none" and comp_stats["compression_ratio"] < min_compression_ratio:
                stats["low_compression"] += 1
                continue

            gold_answer = raw_rec.get("gold_answer")
            if (
                verify_with_judge
                and gold_answer
                and parsed.output.relevance != "none"
                and not _verify_with_judge(client, teacher_model, query, reconstructed, gold_answer)
            ):
                stats["failed_judge"] += 1
                continue

            canonical_json = json.dumps(parsed.output.model_dump(), ensure_ascii=False)
            full_messages = [*messages, {"role": "assistant", "content": canonical_json}]
            approx_in = sum(estimate_tokens(m["content"]) for m in messages)

            out_rec = {
                "id": raw_rec.get("id", f"wild_{stats['total']:05d}"),
                "source": f"wild_{modality}",
                "modality": modality,
                "length_bucket": "2k-4k" if approx_in <= 4200 else ("8k" if approx_in <= 8500 else ("16k" if approx_in <= 17000 else "32k")),
                "approx_input_tokens": approx_in,
                "query": query,
                "raw_text": raw_text,
                "valid_block_ids": valid_ids,
                "gold_blocks": parsed.output.kept_blocks,
                "gold_answer": gold_answer,
                "is_negative": parsed.output.relevance == "none",
                "messages": full_messages,
            }
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            stats["kept"] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill wild Agent logs into Ling-Compress JSONL.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/wild_distilled.jsonl"))
    parser.add_argument("--teacher-base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-72B-Instruct")
    parser.add_argument("--teacher-api-key", type=str, default="local-no-key-needed")
    parser.add_argument("--min-compression-ratio", type=float, default=3.0)
    parser.add_argument("--verify-with-judge", action="store_true")
    args = parser.parse_args()

    stats = distill_file(
        input_path=args.input,
        output_path=args.output,
        teacher_base_url=args.teacher_base_url,
        teacher_model=args.teacher_model,
        teacher_api_key=args.teacher_api_key,
        min_compression_ratio=args.min_compression_ratio,
        verify_with_judge=args.verify_with_judge,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
