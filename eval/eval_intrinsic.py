"""Auditable 3-state intrinsic evaluation for Ling-Compress models & zero-GPU baselines.

Features:
- Writes an isolated run directory (`--run-dir`): `meta.json`, `predictions.jsonl` (append-only
  with `--resume`), `failures.jsonl`, `summary.json`, and `report.md`.
- Supports offline recomputation via `--recompute-from <predictions.jsonl>` (zero model calls).
- Reports BOTH raw-model metrics (parse/timeout/OOB = 0) and system fail-open fallback metrics.
- Reports micro token savings, 3x3 state confusion matrix, overclaim rate, All-Hop EM,
  position sensitivity (`head`/`middle`/`tail`/`scattered`), verbatim rate, and P50/P95 latency.
- Supports `--method live|oracle|bm25|head_tail` (plus `--dry-run` alias for `oracle`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from eval.baselines import (
    bm25_select_blocks,
    format_baseline_json,
    head_tail_select_blocks,
)
from eval.metrics import (
    all_hop_exact_recall,
    compute_3state_metrics,
    position_bucket,
    strip_trailing_assistant,
    verify_verbatim_excerpts,
)
from ling_compress.chunkers import chunk_document, estimate_tokens
from ling_compress.rewards import score_single_completion
from ling_compress.schema import parse_compressor_output, reconstruct_context


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _record_state(rec: dict[str, Any]) -> str:
    return str(rec.get("gold_state") or ("none" if rec.get("is_negative") else "high"))


def _render_report_md(report: dict[str, Any]) -> str:
    ov = report["overall"]
    lines = [
        f"# Intrinsic Eval Report — `{report['mode']}`",
        "",
        "## Overall (3-State, Dual Raw vs System口径)",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| Samples (N / Neg) | {int(ov['count'])} / {int(ov['neg_count'])} |",
        f"| Strict JSON% / Schema% | {ov['strict_json_rate']}% / {ov['schema_valid_rate']}% |",
        f"| OOB% / All-OOB% / Timeout% / Fallback% | {ov['oob_pointer_rate']}% / {ov['all_oob_rate']}% / {ov['timeout_rate']}% / {ov['fallback_rate']}% |",
        f"| Verbatim Byte-Exact% | {ov['verbatim_rate']}% |",
        f"| Block Recall% / Precision% / F1% | {ov['block_recall']}% / {ov['block_precision']}% / {ov['block_f1']}% |",
        f"| **All-Hop Exact Match%** | **{ov['all_hop_em']}%** |",
        f"| **3-State Macro F1% / Refusal F1%** | **{ov['state_macro_f1']}% / {ov['refusal_f1']}%** |",
        f"| **Overclaim Rate% (`partial`/`none` → `high`)** | **{ov['overclaim_rate']}%** |",
        f"| Raw Model Micro Token Saved% (Ratio) | {ov['raw_model']['token_saved_pct']}% ({ov['raw_model']['effective_compression_ratio']}x) |",
        f"| System Micro Token Saved% (Ratio) | {ov['system']['token_saved_pct']}% ({ov['system']['effective_compression_ratio']}x) |",
        f"| Mean Reward | {ov['mean_reward']} |",
        f"| Latency P50 / P95 (ms) | {ov['p50_latency_ms']} / {ov['p95_latency_ms']} |",
        "",
        "## By Modality",
        "",
        "| Modality | N | Recall% | All-Hop EM% | State F1% | Overclaim% | Refusal F1% | Sys Saved% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mod, m in report["by_modality"].items():
        lines.append(
            f"| `{mod}` | {int(m['count'])} | {m['block_recall']} | {m['all_hop_em']} | "
            f"{m['state_macro_f1']} | {m['overclaim_rate']} | {m['refusal_f1']} | "
            f"{m['system']['token_saved_pct']}% |"
        )
    lines.extend(
        [
            "",
            "## By Evidence Position",
            "",
            "| Position | N | Recall% | All-Hop EM% |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for pos, m in report["by_position"].items():
        lines.append(f"| `{pos}` | {int(m['count'])} | {m['block_recall']} | {m['all_hop_em']} |")

    lines.extend(["", "## 3×3 State Confusion Matrix (gold → pred)", "", "| gold \\ pred | high | partial | none | invalid |", "| :--- | :---: | :---: | :---: | :---: |"])
    for g in ("high", "partial", "none"):
        c = ov["confusion"][g]
        lines.append(f"| `{g}` | {c['high']} | {c['partial']} | {c['none']} | {c['invalid']} |")
    return "\n".join(lines) + "\n"


def aggregate_predictions(rows: list[dict[str, Any]], mode_label: str) -> dict[str, Any]:
    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mod[r["modality"]].append(r)
        by_bucket[r["length_bucket"]].append(r)
        by_pos[r.get("position_bucket", "none")].append(r)
    return {
        "mode": mode_label,
        "overall": compute_3state_metrics(rows),
        "by_modality": {k: compute_3state_metrics(v) for k, v in sorted(by_mod.items())},
        "by_length_bucket": {k: compute_3state_metrics(v) for k, v in sorted(by_bucket.items())},
        "by_position": {k: compute_3state_metrics(v) for k, v in sorted(by_pos.items())},
    }


def _evaluate_one(
    rec: dict[str, Any],
    method: str,
    client: OpenAI | None,
    model_name: str,
    enable_thinking: bool,
    prompt_mode: str,
) -> dict[str, Any]:
    blocks = chunk_document(rec["raw_text"], modality=rec["modality"])
    valid_ids = [b.block_id for b in blocks]
    block_tok_map = {b.block_id: b.approx_tokens for b in blocks}
    orig_tokens = sum(b.approx_tokens for b in blocks)
    gold_blocks = list(rec.get("gold_blocks", []))
    gold_state = _record_state(rec)
    is_neg = gold_state == "none"

    t0 = time.perf_counter()
    api_error = False
    error_msg: str | None = None
    reply = ""

    if method == "oracle":
        if rec["messages"][-1].get("role") == "assistant":
            reply = rec["messages"][-1]["content"]
        else:
            reply = format_baseline_json(rec["modality"], gold_blocks)
    elif method == "bm25":
        reply = format_baseline_json(rec["modality"], bm25_select_blocks(rec["query"], blocks))
    elif method == "head_tail":
        reply = format_baseline_json(rec["modality"], head_tail_select_blocks(blocks))
    else:
        assert client is not None
        prompt_msgs = strip_trailing_assistant(rec["messages"])
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=prompt_msgs,  # type: ignore[arg-type]
                temperature=0.0,
                max_tokens=1536 if enable_thinking else 384,
                extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
            )
            reply = (resp.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001 — record timeout/error instead of aborting eval run
            api_error = True
            error_msg = f"{type(exc).__name__}: {exc}"

    latency_ms = (time.perf_counter() - t0) * 1000.0

    if api_error:
        return {
            "id": rec["id"],
            "group_id": rec.get("group_id", rec["id"]),
            "modality": rec["modality"],
            "length_bucket": rec["length_bucket"],
            "position_bucket": position_bucket(gold_blocks, valid_ids),
            "gold_state": gold_state,
            "pred_state": None,
            "is_negative": is_neg,
            "strict_json_only": False,
            "schema_valid": False,
            "has_oob": False,
            "all_blocks_oob": False,
            "api_error": True,
            "error": error_msg,
            "fallback_to_raw": True,
            "fallback_reason": error_msg,
            "verbatim_ok": False,
            "block_recall": 0.0,
            "block_precision": 0.0,
            "all_hop_em": 0.0,
            "gold_blocks": gold_blocks,
            "pred_blocks": [],
            "raw_reply": "",
            "orig_tokens": orig_tokens,
            "raw_comp_tokens": orig_tokens,
            "sys_comp_tokens": orig_tokens,
            "reward_total": 0.0,
            "latency_ms": round(latency_ms, 2),
        }

    parsed = parse_compressor_output(reply, valid_block_ids=valid_ids)
    reward = score_single_completion(
        completion_text=reply,
        valid_block_ids=valid_ids,
        gold_blocks=gold_blocks,
        is_negative=is_neg,
        gold_state=gold_state,  # type: ignore[arg-type]
        block_token_counts=block_tok_map,
    )

    pred_state: str | None = None
    pred_blocks: list[str] = []
    block_recall = 0.0
    block_precision = 0.0
    all_hop = 0.0
    verbatim_ok = False
    fallback_to_raw = False
    fallback_reason: str | None = None
    raw_comp_tokens = orig_tokens
    sys_comp_tokens = orig_tokens

    if not parsed.is_schema_valid or parsed.output is None:
        fallback_to_raw = True
        fallback_reason = "invalid_json" if not parsed.is_valid_json else "invalid_schema"
    elif parsed.all_blocks_oob:
        fallback_to_raw = True
        fallback_reason = "all_blocks_out_of_bounds"
    else:
        out = parsed.output
        pred_state = out.relevance
        pred_blocks = parsed.valid_kept_blocks
        pred_set = set(pred_blocks)
        gold_set = set(gold_blocks)
        if not is_neg and gold_set:
            block_recall = len(pred_set & gold_set) / len(gold_set)
            block_precision = len(pred_set & gold_set) / max(1, len(pred_set))
        all_hop = all_hop_exact_recall(pred_blocks, gold_blocks, gold_state)
        verbatim_ok = verify_verbatim_excerpts(rec["raw_text"], blocks, pred_blocks)
        comp_text, stats = reconstruct_context(blocks, out, mode=prompt_mode)  # type: ignore[arg-type]
        raw_comp_tokens = int(stats["compressed_tokens"])
        sys_comp_tokens = raw_comp_tokens
        if not comp_text:
            raw_comp_tokens = estimate_tokens("", modality=rec["modality"])

    return {
        "id": rec["id"],
        "group_id": rec.get("group_id", rec["id"]),
        "modality": rec["modality"],
        "length_bucket": rec["length_bucket"],
        "position_bucket": position_bucket(gold_blocks, valid_ids),
        "gold_state": gold_state,
        "pred_state": pred_state,
        "is_negative": is_neg,
        "strict_json_only": parsed.strict_json_only,
        "schema_valid": parsed.is_schema_valid,
        "has_oob": bool(parsed.out_of_bounds_ids),
        "all_blocks_oob": parsed.all_blocks_oob,
        "api_error": False,
        "error": parsed.error,
        "fallback_to_raw": fallback_to_raw,
        "fallback_reason": fallback_reason,
        "verbatim_ok": verbatim_ok,
        "block_recall": round(block_recall, 4),
        "block_precision": round(block_precision, 4),
        "all_hop_em": all_hop,
        "gold_blocks": gold_blocks,
        "pred_blocks": pred_blocks,
        "raw_reply": reply,
        "orig_tokens": orig_tokens,
        "raw_comp_tokens": raw_comp_tokens,
        "sys_comp_tokens": sys_comp_tokens,
        "reward_total": reward["total"],
        "latency_ms": round(latency_ms, 2),
    }


def _write_run_outputs(run_dir: Path, rows: list[dict[str, Any]], mode_label: str) -> dict[str, Any]:
    report = aggregate_predictions(rows, mode_label=mode_label)
    (run_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = _render_report_md(report)
    (run_dir / "report.md").write_text(md, encoding="utf-8")

    failures = [
        r
        for r in rows
        if r["fallback_to_raw"] or r["pred_state"] != r["gold_state"] or r["all_hop_em"] < 1.0 or r["has_oob"]
    ]
    with (run_dir / "failures.jsonl").open("w", encoding="utf-8") as fh:
        for f in failures:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditable 3-state intrinsic evaluator for Ling-Compress.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/splits/test.jsonl"))
    parser.add_argument("--method", choices=["live", "oracle", "bm25", "head_tail"], default="live")
    parser.add_argument("--dry-run", action="store_true", help="Alias for --method oracle.")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default="Ling-3.0-tiny")
    parser.add_argument("--api-key", type=str, default="local-no-key-needed")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--prompt-mode", choices=["pure_pointer", "hybrid"], default="pure_pointer")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--run-dir", type=Path, default=None, help="Isolated output directory.")
    parser.add_argument("--resume", action="store_true", help="Skip sample IDs already in predictions.jsonl.")
    parser.add_argument("--recompute-from", type=Path, default=None, help="Offline recompute summary from predictions.jsonl.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional extra summary JSON path.")
    args = parser.parse_args()

    if args.recompute_from is not None:
        rows = [
            json.loads(line)
            for line in args.recompute_from.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        out_dir = args.run_dir or args.recompute_from.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = args.recompute_from.parent / "meta.json"
        mode_label = json.loads(meta_path.read_text(encoding="utf-8")).get("mode", "recomputed") if meta_path.exists() else "recomputed"
        report = _write_run_outputs(out_dir, rows, mode_label=mode_label)
        print(_render_report_md(report))
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    method = "oracle" if args.dry_run else args.method
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.run_dir or Path(f"outputs/runs/intrinsic_{method}_{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.jsonl"

    records = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        records = records[: args.max_samples]

    done_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done_ids.add(r["id"])

    mode_label = (
        f"{method}"
        if method != "live"
        else f"{args.model} (thinking={args.enable_thinking}, mode={args.prompt_mode})"
    )
    meta = {
        "mode": mode_label,
        "method": method,
        "dataset": str(args.dataset),
        "dataset_sha256": _file_sha256(args.dataset),
        "total_records": len(records),
        "prompt_mode": args.prompt_mode,
        "enable_thinking": args.enable_thinking,
        "timestamp_utc": stamp,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout) if method == "live" else None

    with pred_path.open("a", encoding="utf-8") as fout:
        for rec in records:
            if rec["id"] in done_ids:
                continue
            row = _evaluate_one(
                rec=rec,
                method=method,
                client=client,
                model_name=args.model,
                enable_thinking=args.enable_thinking,
                prompt_mode=args.prompt_mode,
            )
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            rows.append(row)

    report = _write_run_outputs(run_dir, rows, mode_label=mode_label)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(_render_report_md(report))
    print(f"Saved run artifacts to {run_dir}")


if __name__ == "__main__":
    main()
