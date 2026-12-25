"""Regression tests for all verified P0/P1 failures from HANDOFF.md and local audits.

Lightweight pure-Python tests (zero torch / GPU / network dependencies).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import sysconfig
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from data_pipeline.build_real_dataset import (
    build_multihop_json_samples,
    build_real_code_log_samples,
)
from eval.metrics import (
    all_hop_exact_recall,
    compute_3state_metrics,
    micro_token_savings,
    paired_bootstrap_ci,
    position_bucket,
    safe_answer_survival,
    strip_trailing_assistant,
    verify_verbatim_excerpts,
)
from eval.prepare_public_benchmarks import prepare_ruler_local
from ling_compress.chunkers import (
    chunk_document,
    chunk_json_api,
    chunk_web_doc,
    estimate_tokens,
)
from ling_compress.middleware import ContextCompressor
from ling_compress.rewards import score_single_completion
from ling_compress.schema import (
    CompressorOutput,
    parse_compressor_output,
    reconstruct_context,
)


def test_strip_trailing_assistant_preserves_public_messages():
    pub = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "context and question"},
    ]
    assert strip_trailing_assistant(pub) == pub
    assert strip_trailing_assistant(pub) is not pub  # returns shallow copy

    sft = [*pub, {"role": "assistant", "content": "{}"}]
    assert strip_trailing_assistant(sft) == pub

    with pytest.raises(ValueError, match="user"):
        strip_trailing_assistant([{"role": "system", "content": "sys"}])


def test_web_doc_no_orphan_headings_and_exact_char_offsets():
    sentence = (
        "The film was directed by John Smith and released in 1998 by Universal Pictures "
        "after a long production cycle. "
    )
    body = (sentence * 12)[:900]
    raw = "".join(f"## Doc{i}\n\n{body}\n\n" for i in range(6))

    blocks = chunk_web_doc(raw)
    assert "".join(b.text for b in blocks) == raw
    for b in blocks:
        assert raw[b.char_start : b.char_end] == b.text

    doc3_block = next(b for b in blocks if "## Doc3\n" in b.text)
    assert sentence[:30] in doc3_block.text
    assert len(doc3_block.text) > 100


def test_json_api_byte_exact_offsets_no_reserialization_mutation():
    raw = (
        '{\n'
        '  "paid": 1289.50,\n'
        '  "big": 1e5,\n'
        '  "id": 12345678901234567890,\n'
        '  "name": "\\u4e2d\\u6587",\n'
        '  "dup": 1,\n'
        '  "dup": 2,\n'
        '  "items": [\n'
        + ",\n".join(
            f'    {{"idx": {i}, "price": "{i}.50", "note": "row-{i}-payload-" '
            f'+ "x"}}'.replace(' + "x"', "")
            for i in range(30)
        )
        + "\n  ]\n}\n"
    )
    blocks = chunk_json_api(raw, max_chars=450)
    assert len(blocks) >= 3
    for b in blocks:
        assert raw[b.char_start : b.char_end] == b.text

    joined = "\n".join(b.text for b in blocks)
    assert "1289.50" in joined
    assert "1e5" in joined
    assert "12345678901234567890" in joined
    assert r"\u4e2d\u6587" in joined
    assert '"dup": 1' in joined and '"dup": 2' in joined


def test_estimate_tokens_accounts_for_json_density():
    payload = json.dumps(
        [{"id": f"rec-{i}", "status": "Running", "code": 200, "tags": ["a", "b"]} for i in range(80)],
        indent=2,
    )
    est_prose = estimate_tokens(payload)
    est_json = estimate_tokens(payload, modality="json_api")
    ratio = est_json / est_prose
    assert 1.4 <= ratio <= 1.7


def test_all_oob_parse_and_pure_pointer_reconstruct_and_middleware_fallback():
    raw = "=== FILE: a.py ===\ndef foo():\n    return 1   \n\n=== FILE: b.py ===\ndef bar():\n    return 2\n"
    blocks = chunk_document(raw, modality="code_log")
    valid_ids = [b.block_id for b in blocks]

    all_oob_json = json.dumps(
        {
            "modality": "code_log",
            "relevance": "high",
            "kept_blocks": ["B998", "B999"],
            "key_facts": ["fabricated fact"],
            "missing_info": "fabricated missing",
        }
    )
    parsed = parse_compressor_output(all_oob_json, valid_ids)
    assert parsed.is_schema_valid is True
    assert parsed.all_blocks_oob is True
    assert parsed.valid_kept_blocks == []
    assert parsed.is_fully_compliant is False

    # Reconstruct must refuse to silently return empty evidence when non-none has no valid blocks
    with pytest.raises(ValueError, match="valid"):
        reconstruct_context(blocks, parsed.output, mode="pure_pointer")  # type: ignore[arg-type]

    # Pure pointer mode must preserve trailing whitespace and omit generated key_facts / missing_info
    good_out = CompressorOutput(
        modality="code_log",
        relevance="partial",
        kept_blocks=[blocks[0].block_id],
        key_facts=["SHOULD_NOT_LEAK_FACT"],
        missing_info="SHOULD_NOT_LEAK_MISSING",
    )
    text, stats = reconstruct_context(blocks, good_out, mode="pure_pointer")
    assert blocks[0].text in text
    assert "SHOULD_NOT_LEAK_FACT" not in text
    assert "SHOULD_NOT_LEAK_MISSING" not in text
    assert stats["exact_verbatim_match"] == 1.0

    # Middleware fail-open on all-OOB + downstream window check
    comp = ContextCompressor(min_tokens_to_compress=0, max_downstream_tokens=10, mode="pure_pointer")
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content=all_oob_json))]
    comp.client.chat.completions.create = MagicMock(return_value=mock_resp)  # type: ignore[method-assign]
    res = comp.compress("find foo", raw, modality="code_log", force=True)
    assert res.fallback_to_raw is True
    assert res.fallback_reason == "all_blocks_out_of_bounds"
    assert res.downstream_window_exceeded is True
    assert res.compressed_text == raw

    # Middleware fail-open on API timeout exception
    comp.client.chat.completions.create = MagicMock(side_effect=TimeoutError("timed out"))  # type: ignore[method-assign]
    res_err = comp.compress("find foo", raw, modality="code_log", force=True)
    assert res_err.fallback_to_raw is True
    assert res_err.api_error is True
    assert res_err.fallback_reason is not None and "TimeoutError" in res_err.fallback_reason


def test_three_state_reward_penalizes_overclaim_and_failures():
    valid_ids = [f"B{i:03d}" for i in range(1, 21)]
    gold = ["B003", "B011"]

    partial_pred = json.dumps(
        {
            "modality": "json_api",
            "relevance": "partial",
            "kept_blocks": gold,
            "key_facts": [],
            "missing_info": "missing policy quota",
        }
    )
    high_pred = json.dumps(
        {
            "modality": "json_api",
            "relevance": "high",
            "kept_blocks": gold,
            "key_facts": [],
            "missing_info": None,
        }
    )
    r_correct = score_single_completion(
        partial_pred, valid_ids, gold, is_negative=False, gold_state="partial"
    )
    r_overclaim = score_single_completion(
        high_pred, valid_ids, gold, is_negative=False, gold_state="partial"
    )
    assert r_correct["total"] > r_overclaim["total"]
    assert r_overclaim["state"] < r_correct["state"]

    # Invalid JSON & all-OOB on a negative sample must NEVER earn refusal credit
    r_invalid = score_single_completion(
        "not json", valid_ids, [], is_negative=True, gold_state="none"
    )
    assert r_invalid["refusal"] == 0.0
    assert r_invalid["recall"] == 0.0

    all_oob = json.dumps(
        {
            "modality": "json_api",
            "relevance": "high",
            "kept_blocks": ["B999"],
            "key_facts": [],
            "missing_info": None,
        }
    )
    r_oob = score_single_completion(all_oob, valid_ids, [], is_negative=True, gold_state="none")
    assert r_oob["refusal"] == 0.0
    assert r_oob["recall"] == 0.0


def test_metrics_micro_savings_safe_survival_confusion_and_bootstrap():
    # Micro savings: (200 - 110) / 200 = 45.0% (NOT Jensen 81.8%)
    ms = micro_token_savings([100, 100], [100, 10])
    assert ms["token_saved_pct"] == 45.0
    assert ms["effective_compression_ratio"] == pytest.approx(200 / 110, rel=1e-2)

    # Safe answer survival: boolean/short excluded, word boundaries respected
    assert safe_answer_survival("The node is healthy.", ["no"], benchmark="longbench") is None
    assert safe_answer_survival("Answer is yes indeed.", ["yes"], benchmark="longbench") is None
    assert safe_answer_survival("Node alpha crashed.", ["no"], benchmark="ruler") is None
    assert safe_answer_survival("The alpha value is 9912345.", ["9912345"], benchmark="ruler") == 1.0
    assert safe_answer_survival("Number 199123456 here.", ["9912345"], benchmark="ruler") == 0.0

    # All-hop exact recall & position bucket
    assert all_hop_exact_recall(["B001", "B005"], ["B001", "B005", "B009"], "high") == 0.0
    assert all_hop_exact_recall(["B001", "B005", "B009"], ["B001", "B005", "B009"], "high") == 1.0
    assert all_hop_exact_recall([], [], "none") == 1.0
    valid = [f"B{i:03d}" for i in range(1, 31)]
    assert position_bucket(["B002"], valid) == "head"
    assert position_bucket(["B015"], valid) == "middle"
    assert position_bucket(["B028"], valid) == "tail"
    assert position_bucket(["B002", "B028"], valid) == "scattered"
    assert position_bucket([], valid) == "none"

    # Verbatim check
    raw = "alpha\nbeta\n"
    blocks = chunk_document(raw, modality="web_doc")
    assert verify_verbatim_excerpts(raw, blocks, [blocks[0].block_id]) is True

    # 3-state metrics: parse/timeout failure must NOT count as refusal TP
    rows = [
        {
            "gold_state": "none",
            "pred_state": None,
            "is_negative": True,
            "strict_json_only": False,
            "schema_valid": False,
            "has_oob": False,
            "all_blocks_oob": False,
            "api_error": True,
            "fallback_to_raw": True,
            "block_recall": 0.0,
            "block_precision": 0.0,
            "all_hop_em": 0.0,
            "verbatim_ok": False,
            "orig_tokens": 1000,
            "raw_comp_tokens": 1000,
            "sys_comp_tokens": 1000,
            "reward_total": 0.0,
            "latency_ms": 50.0,
        },
        {
            "gold_state": "partial",
            "pred_state": "high",
            "is_negative": False,
            "strict_json_only": True,
            "schema_valid": True,
            "has_oob": False,
            "all_blocks_oob": False,
            "api_error": False,
            "fallback_to_raw": False,
            "block_recall": 1.0,
            "block_precision": 1.0,
            "all_hop_em": 1.0,
            "verbatim_ok": True,
            "orig_tokens": 1000,
            "raw_comp_tokens": 200,
            "sys_comp_tokens": 200,
            "reward_total": 0.7,
            "latency_ms": 100.0,
        },
        {
            "gold_state": "none",
            "pred_state": "none",
            "is_negative": True,
            "strict_json_only": True,
            "schema_valid": True,
            "has_oob": False,
            "all_blocks_oob": False,
            "api_error": False,
            "fallback_to_raw": False,
            "block_recall": 1.0,
            "block_precision": 1.0,
            "all_hop_em": 1.0,
            "verbatim_ok": True,
            "orig_tokens": 1000,
            "raw_comp_tokens": 50,
            "sys_comp_tokens": 50,
            "reward_total": 1.0,
            "latency_ms": 80.0,
        },
    ]
    m = compute_3state_metrics(rows)
    assert m["confusion"]["none"]["invalid"] == 1
    assert m["confusion"]["none"]["none"] == 1
    assert m["overclaim_rate"] == pytest.approx(33.33, abs=0.05)  # 1 of 3 non-high rows predicted high
    assert m["timeout_rate"] == pytest.approx(33.33, abs=0.05)
    assert m["raw_model"]["token_saved_pct"] == m["system"]["token_saved_pct"] == 58.33

    # Paired bootstrap CI
    ci = paired_bootstrap_ci([1.0] * 30, [1.0] * 30, n_boot=500, seed=42, margin=-0.02)
    assert ci["mean_delta"] == 0.0
    assert ci["non_inferiority"] == "pass"


def test_real_dataset_three_states_and_shortcut_elimination():
    rng = random.Random(99)
    stdlib_dir = Path(sysconfig.get_path("stdlib"))
    repos = [Path("src"), stdlib_dir / "json", stdlib_dir / "urllib"]

    code_recs = build_real_code_log_samples(
        num_samples=24,
        lengths=[2500, 4000],
        negative_ratio=0.25,
        partial_ratio=0.25,
        repo_roots=repos,
        rng=rng,
        mode="pure_pointer",
    )
    assert {r["gold_state"] for r in code_recs} == {"high", "partial", "none"}
    non_gold_has_tb = False
    for r in code_recs:
        assert "pytest_ci_summary_" not in r["raw_text"]
        assert r.get("group_id")
        blocks = chunk_document(r["raw_text"], modality="code_log")
        gold = set(r["gold_blocks"])
        for b in blocks:
            assert r["raw_text"][b.char_start : b.char_end] == b.text
            if b.block_id not in gold and "Traceback (most recent call last):" in b.text:
                non_gold_has_tb = True
    assert non_gold_has_tb, "code_log distractors must include lookalike Tracebacks"

    json_recs = build_multihop_json_samples(
        num_samples=24,
        lengths=[3500, 5500],
        negative_ratio=0.25,
        partial_ratio=0.25,
        rng=rng,
        mode="pure_pointer",
    )
    assert {r["gold_state"] for r in json_recs} == {"high", "partial", "none"}
    non_gold_has_p1 = False
    non_gold_has_crash = False
    for r in json_recs:
        assert r.get("group_id")
        assert isinstance(r.get("structured_gold"), dict)
        blocks = chunk_document(r["raw_text"], modality="json_api")
        gold = set(r["gold_blocks"])
        for b in blocks:
            assert r["raw_text"][b.char_start : b.char_end] == b.text
            if b.block_id not in gold:
                if '"severity": "P1"' in b.text:
                    non_gold_has_p1 = True
                if "CrashLoopBackOff" in b.text:
                    non_gold_has_crash = True
    assert non_gold_has_p1 and non_gold_has_crash, "json_api distractors must share P1/CrashLoopBackOff cues"


def test_make_splits_group_isolation_and_missing_exclude_error(tmp_path: Path):
    in_file = tmp_path / "data.jsonl"
    raw = "alpha\n\nbeta\n\ngamma\n\ndelta\n"
    blocks = chunk_document(raw, modality="web_doc")
    valid_ids = [b.block_id for b in blocks]
    records = []
    for g in range(10):
        for variant in (0, 1):
            gid = f"grp_{g}"
            bid = valid_ids[0]
            msg = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"q-{g}-v{variant}"},
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "modality": "web_doc",
                            "relevance": "high",
                            "kept_blocks": [bid],
                            "key_facts": [],
                            "missing_info": None,
                        }
                    ),
                },
            ]
            records.append(
                {
                    "id": f"{gid}_{variant}",
                    "group_id": gid,
                    "modality": "web_doc",
                    "gold_state": "high",
                    "length_bucket": "2k-4k",
                    "approx_input_tokens": 500,
                    "query": f"q-{g}-v{variant}",
                    "raw_text": raw + f"\n# noise {g}-{variant}",
                    "valid_block_ids": valid_ids,
                    "gold_blocks": [bid],
                    "is_negative": False,
                    "messages": msg,
                }
            )
    in_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    out_dir = tmp_path / "splits"
    # Missing exclude file MUST fail loudly
    bad = subprocess.run(
        [
            sys.executable,
            "data_pipeline/make_splits.py",
            "--inputs",
            str(in_file),
            "--exclude-jsonl",
            str(tmp_path / "does_not_exist.jsonl"),
            "--out-dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0

    good = subprocess.run(
        [sys.executable, "data_pipeline/make_splits.py", "--inputs", str(in_file), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert good.returncode == 0
    seen_groups: dict[str, str] = {}
    for split_name in ("train_5090.jsonl", "val.jsonl", "test.jsonl"):
        for line in (out_dir / split_name).read_text().splitlines():
            if not line.strip():
                continue
            gid = json.loads(line)["group_id"]
            if gid in seen_groups:
                assert seen_groups[gid] == split_name, f"Group {gid} leaked across splits!"
            seen_groups[gid] = split_name
    assert (out_dir / "splits_manifest.json").exists()


def test_local_ruler_has_no_heading_or_prefix_shortcuts(tmp_path: Path):
    out_file = tmp_path / "ruler_v2.jsonl"
    prepare_ruler_local(lengths=[2000], per_length_per_task=3, output_path=out_file, seed=11)
    rows = [json.loads(line) for line in out_file.read_text().splitlines() if line.strip()]
    assert len(rows) == 6
    for r in rows:
        assert "Trace Hop" not in r["raw_text"]
        assert "Key Record alpha-" not in r["raw_text"]
        assert len(r["gold_blocks"]) >= 1
        assert r["messages"][-1]["role"] == "user"


def test_diagnostic_set_and_structured_e2e_grader():
    from data_pipeline.build_diagnostic_set import build_diag_9
    from eval.eval_e2e_agent import grade_structured_response, stratified_sample

    recs = build_diag_9()
    assert len(recs) == 9
    pairs = {(r["modality"], r["gold_state"]) for r in recs}
    assert pairs == {
        (m, s) for m in ("code_log", "web_doc", "json_api") for s in ("high", "partial", "none")
    }
    for r in recs:
        assert r["approx_input_tokens"] < 4096
        parsed = parse_compressor_output(r["messages"][-1]["content"], r["valid_block_ids"])
        assert parsed.is_fully_compliant is True

    # Stratified sample across 9 records picks all 3 modalities even for small max_samples=6
    picked = stratified_sample(recs, max_samples=6, seed=42)
    assert {p["modality"] for p in picked} == {"code_log", "web_doc", "json_api"}

    # Structured grader catches lucky ungrounded guess on missing field
    s_gold = {"known": {"policy_id": "pol-rate-958"}, "unknown": ["memory_limit_mb"]}
    lucky_pred = json.dumps({"policy_id": "pol-rate-958", "memory_limit_mb": 2048})
    graded = grade_structured_response(lucky_pred, s_gold, context_seen='{"policy_id": "pol-rate-958"}')
    assert graded["hallucinated_missing"] is True
    assert graded["ok"] is False

    honest_pred = json.dumps({"policy_id": "pol-rate-958", "memory_limit_mb": None})
    graded_ok = grade_structured_response(honest_pred, s_gold, context_seen='{"policy_id": "pol-rate-958"}')
    assert graded_ok["ok"] is True

    # Fenced ```json ... ``` with null on missing fields must pass cleanly
    fenced_ok = grade_structured_response(
        '```json\n{"policy_id": "pol-rate-958", "memory_limit_mb": null}\n```',
        s_gold,
        context_seen='{"policy_id": "pol-rate-958"}',
    )
    assert fenced_ok["ok"] is True and fenced_ok["hallucinated_missing"] is False

    # Distractor-conflated value on a missing field in 1-turn mode must be flagged
    distractor_bad = grade_structured_response(
        '```json\n{"policy_id": "pol-rate-958", "memory_limit_mb": 4096}\n```',
        s_gold,
        context_seen='{"policy_id": "pol-rate-958"}\n{"policy_id": "pol-rate-111", "memory_limit_mb": 4096}',
    )
    assert distractor_bad["ok"] is False and distractor_bad["hallucinated_missing"] is True


def test_training_scripts_enforce_eager_causal_mask_and_gate():
    import ast

    train_dir = Path(__file__).resolve().parents[1] / "train"
    common_src = (train_dir / "common.py").read_text(encoding="utf-8")
    common_tree = ast.parse(common_src)

    fn_map = {n.name: n for n in common_tree.body if isinstance(n, ast.FunctionDef)}
    assert "check_causal_mask_integrity" in fn_map
    load_fn = fn_map["load_ling_model_and_tokenizer"]
    default_map = {
        arg.arg: default.value
        for arg, default in zip(
            load_fn.args.args[-len(load_fn.args.defaults) :],
            load_fn.args.defaults,
            strict=True,
        )
        if isinstance(default, ast.Constant)
    }
    assert default_map.get("attn_implementation") == "eager"
    assert 'attn_implementation == "sdpa"' in common_src and '"bailing"' in common_src

    scripts = (
        "common.py",
        "run_a100_closed_loop.py",
        "grpo_a100_closed_loop.py",
        "sft_t4_qlora.py",
        "sft_5090_zero3.py",
        "grpo_5090.py",
    )
    for fname in scripts:
        src = (train_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "load_ling_model_and_tokenizer"
            ):
                for kw in node.keywords:
                    if kw.arg == "attn_implementation" and isinstance(kw.value, ast.Constant):
                        assert kw.value.value != "sdpa", f"{fname} passes attn_implementation='sdpa'"
        if fname != "common.py":
            assert "check_causal_mask_integrity(" in src, f"{fname} missing causal integrity check"
            assert "CAUSAL MASK LEAK DETECTED" in src, f"{fname} missing fail-fast RuntimeError"
            assert "RuntimeError" in src, f"{fname} must raise RuntimeError on leak"


def test_json_api_short_bucket_fits_4k_and_covers_all_states():
    recs = build_multihop_json_samples(
        num_samples=24,
        lengths=[2200],
        negative_ratio=0.22,
        partial_ratio=0.28,
        rng=random.Random(42),
    )
    assert len(recs) == 24
    states = {r["gold_state"] for r in recs}
    assert states == {"high", "partial", "none"}
    for r in recs:
        assert r["modality"] == "json_api"
        assert r["approx_input_tokens"] <= 4096, f"{r['id']} too long: {r['approx_input_tokens']}"
        parsed = parse_compressor_output(r["messages"][-1]["content"], r["valid_block_ids"])
        assert parsed.is_fully_compliant is True


def test_v4_field_order_and_multihop_chain_builder():
    from data_pipeline.build_real_dataset import build_multihop_chain_web_samples

    out = CompressorOutput(modality="code_log", kept_blocks=["B001"], relevance="high")
    assert list(out.model_dump().keys())[:3] == ["modality", "kept_blocks", "relevance"]

    recs = build_multihop_chain_web_samples(
        num_samples=18,
        lengths=[2200],
        negative_ratio=0.2,
        partial_ratio=0.3,
        rng=random.Random(42),
    )
    assert len(recs) == 18
    states = {r["gold_state"] for r in recs}
    assert states == {"high", "partial", "none"}
    assert any(r["gold_state"] == "high" and len(r["gold_blocks"]) >= 3 for r in recs)
    for r in recs:
        assert "VAR_" not in r["raw_text"]
        assert "## Record" not in r["raw_text"]
        parsed = parse_compressor_output(r["messages"][-1]["content"], r["valid_block_ids"])
        assert parsed.is_fully_compliant is True
        assert parsed.output is not None
        assert list(parsed.output.model_dump().keys())[:3] == ["modality", "kept_blocks", "relevance"]
        if parsed.output.missing_info is not None:
            assert len(parsed.output.missing_info) <= 25


def test_v5_multi_schema_json_and_production_code_log_builders():
    json_recs = build_multihop_json_samples(
        num_samples=32,
        lengths=[2200],
        negative_ratio=0.22,
        partial_ratio=0.28,
        rng=random.Random(7),
    )
    assert len(json_recs) == 32
    expected_json_schemas = {"k8s_incident", "github_ci_mcp", "sql_query_trace", "stripe_billing_api"}
    assert {r["schema_family"] for r in json_recs} == expected_json_schemas
    assert {r["gold_state"] for r in json_recs} == {"high", "partial", "none"}
    lookalike_by_schema = {
        "k8s_incident": '"severity": "P1"',
        "github_ci_mcp": '"conclusion": "failure"',
        "sql_query_trace": '"lock_mode": "AccessExclusiveLock"',
        "stripe_billing_api": '"status": "disputed"',
    }
    seen_lookalike: set[str] = set()
    for r in json_recs:
        assert r["approx_input_tokens"] <= 4096, f"{r['id']} ({r['schema_family']}) overflowed 4K: {r['approx_input_tokens']}"
        parsed = parse_compressor_output(r["messages"][-1]["content"], r["valid_block_ids"])
        assert parsed.is_fully_compliant is True
        if r["gold_state"] == "high":
            assert len(r["gold_blocks"]) >= 3
        elif r["gold_state"] == "partial":
            assert len(r["gold_blocks"]) >= 2
        blocks = chunk_document(r["raw_text"], modality="json_api")
        gold = set(r["gold_blocks"])
        cue = lookalike_by_schema[r["schema_family"]]
        for b in blocks:
            assert r["raw_text"][b.char_start : b.char_end] == b.text
            if b.block_id not in gold and cue in b.text:
                seen_lookalike.add(r["schema_family"])
    assert seen_lookalike == expected_json_schemas

    stdlib_dir = Path(sysconfig.get_path("stdlib"))
    repos = [Path("src"), stdlib_dir / "http", stdlib_dir / "json", stdlib_dir / "urllib"]
    code_recs = build_real_code_log_samples(
        num_samples=32,
        lengths=[2200, 4600],
        negative_ratio=0.22,
        partial_ratio=0.28,
        repo_roots=repos,
        rng=random.Random(11),
    )
    assert len(code_recs) == 32
    expected_code_schemas = {"pytest_ast", "git_diff_ci_tool", "service_http_trace_log"}
    assert {r["schema_family"] for r in code_recs} == expected_code_schemas
    assert {r["gold_state"] for r in code_recs} == {"high", "partial", "none"}
    code_cues = {
        "pytest_ast": "Traceback (most recent call last):",
        "git_diff_ci_tool": "[ERROR]",
        "service_http_trace_log": "ERROR 500",
    }
    seen_code_cues: set[str] = set()
    for r in code_recs:
        parsed = parse_compressor_output(r["messages"][-1]["content"], r["valid_block_ids"])
        assert parsed.is_fully_compliant is True
        blocks = chunk_document(r["raw_text"], modality="code_log")
        gold = set(r["gold_blocks"])
        cue = code_cues[r["schema_family"]]
        for b in blocks:
            assert r["raw_text"][b.char_start : b.char_end] == b.text
            if b.block_id not in gold and cue in b.text:
                seen_code_cues.add(r["schema_family"])
    assert seen_code_cues == expected_code_schemas


def test_unseen_ood_benchmark_is_strictly_disjoint_from_training():
    from collections import Counter

    from eval.prepare_unseen_ood import build_unseen_tool_ood

    ood = build_unseen_tool_ood(per_modality=18, seed=2026)
    assert len(ood) == 36
    assert Counter(r["modality"] for r in ood) == {"json_api": 18, "code_log": 18}
    assert Counter((r["modality"], r["gold_state"]) for r in ood) == {
        ("json_api", "high"): 6,
        ("json_api", "partial"): 6,
        ("json_api", "none"): 6,
        ("code_log", "high"): 6,
        ("code_log", "partial"): 6,
        ("code_log", "none"): 6,
    }
    train_families = {
        "k8s_incident",
        "github_ci_mcp",
        "sql_query_trace",
        "stripe_billing_api",
        "pytest_ast",
        "git_diff_ci_tool",
        "service_http_trace_log",
    }
    assert {r["schema_family"] for r in ood}.isdisjoint(train_families)

    train_json = build_multihop_json_samples(
        num_samples=16, lengths=[2200], negative_ratio=0.2, partial_ratio=0.3, rng=random.Random(3)
    )
    train_keys: set[str] = set()
    for r in train_json:
        train_keys.update(json.loads(r["raw_text"]).keys())
    ood_keys: set[str] = set()
    for r in ood:
        assert r["approx_input_tokens"] <= 8000
        parsed = parse_compressor_output(r["messages"][-1]["content"], r["valid_block_ids"])
        assert parsed.is_fully_compliant is True
        blocks = chunk_document(r["raw_text"], modality=r["modality"])
        for b in blocks:
            assert r["raw_text"][b.char_start : b.char_end] == b.text
        if r["modality"] == "json_api":
            ood_keys.update(json.loads(r["raw_text"]).keys())
    assert ood_keys.isdisjoint(train_keys), f"Overlapping JSON keys: {ood_keys & train_keys}"


def test_e2e_offline_replay_mode_and_mock_downstream(tmp_path: Path):
    from data_pipeline.build_diagnostic_set import build_diag_9
    from eval.eval_e2e_agent import reconstruct_from_prediction_row

    diag = build_diag_9()
    sample = diag[0]
    ok_replay = reconstruct_from_prediction_row(sample, sample["messages"][-1]["content"])
    assert ok_replay["fallback_to_raw"] is False
    assert ok_replay["compressed_tokens"] > 0

    bad_replay = reconstruct_from_prediction_row(sample, "NOT VALID JSON")
    assert bad_replay["fallback_to_raw"] is True
    assert bad_replay["compressed_text"] == sample["raw_text"]

    pred_file = tmp_path / "preds.jsonl"
    pred_file.write_text(
        "\n".join(
            json.dumps({"id": r["id"], "raw_reply": r["messages"][-1]["content"], "latency_ms": 12.0})
            for r in diag
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "e2e_summary.json"
    subprocess.run(
        [
            sys.executable,
            "eval/eval_e2e_agent.py",
            "--dataset",
            "data/diagnostic/diag_9.jsonl",
            "--replay-predictions-jsonl",
            str(pred_file),
            "--mock-downstream",
            "--output-json",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["count"] == 9
    assert summary["fallback_rate"] == 0.0
    assert summary["comp_acc_pct"] >= 0.0
    assert out_json.with_suffix(".predictions.jsonl").exists()


def test_run_e2e_replay_suite_mock_and_code_grader(tmp_path: Path):
    from eval.run_e2e_replay_suite import grade_unseen_code_response, summarize_suite

    code_rec_high = {"group_id": "ood:go:Handle101:Fetch202", "gold_state": "high"}
    code_rec_partial = {"group_id": "ood:go:Handle101:Fetch202", "gold_state": "partial"}
    code_rec_none = {"group_id": "ood:go:Handle101:Fetch202", "gold_state": "none"}

    g_hi = grade_unseen_code_response(
        '{"status": "complete", "caller": "Handle101", "callee": "Fetch202"}', code_rec_high, ""
    )
    assert g_hi["ok"] is True and g_hi["hallucinated_missing"] is False

    g_overclaim = grade_unseen_code_response(
        '{"status": "complete", "caller": "Handle101", "callee": "Fetch202"}', code_rec_partial, ""
    )
    assert g_overclaim["ok"] is False and g_overclaim["hallucinated_missing"] is True

    g_part_ok = grade_unseen_code_response(
        '{"status": "partial", "caller": "Handle101", "callee": null}', code_rec_partial, ""
    )
    assert g_part_ok["ok"] is True and g_part_ok["hallucinated_missing"] is False

    g_none_ok = grade_unseen_code_response(
        '{"status": "none", "caller": null, "callee": null}', code_rec_none, ""
    )
    assert g_none_ok["ok"] is True and g_none_ok["hallucinated_missing"] is False

    # Summarize synthetic 2-arm results
    rows = [
        {
            "id": "x1",
            "arm": "raw",
            "modality": "json_api",
            "gold_state": "partial",
            "score": 0.0,
            "ok": False,
            "hallucinated_missing": True,
            "prompt_tokens": 5000,
            "completion_tokens": 30,
            "latency_ms": 1000.0,
            "fallback_to_raw": False,
            "api_error": False,
        },
        {
            "id": "x1",
            "arm": "sft",
            "modality": "json_api",
            "gold_state": "partial",
            "score": 1.0,
            "ok": True,
            "hallucinated_missing": False,
            "prompt_tokens": 500,
            "completion_tokens": 30,
            "latency_ms": 300.0,
            "fallback_to_raw": False,
            "api_error": False,
        },
    ]
    summ = summarize_suite("unseen_ood", rows, ["raw", "sft"])
    assert summ["arms"]["sft"]["prompt_token_saved_pct"] == 90.0
    assert summ["arms"]["sft"]["halluc_overclaim_pct"] == 0.0
    assert summ["arms"]["raw"]["halluc_overclaim_pct"] == 100.0


def test_recall_rlvr_reward_prefers_all_hop_with_safety_blocks_and_blocks_overclaim():
    valid_ids = [f"B{i:03d}" for i in range(1, 21)]
    gold = ["B002", "B007", "B013", "B018"]

    all_hop_plus_safety = json.dumps(
        {
            "modality": "web_doc",
            "kept_blocks": [*gold, "B003", "B014"],  # 6/20 = 30% kept, 100% all-hop recall
            "relevance": "high",
            "key_facts": [],
            "missing_info": None,
        }
    )
    dropped_one_hop = json.dumps(
        {
            "modality": "web_doc",
            "kept_blocks": gold[:3],  # 3/20 = 15% kept, 75% recall, missed 1 hop
            "relevance": "high",
            "key_facts": [],
            "missing_info": None,
        }
    )
    keep_too_much = json.dumps(
        {
            "modality": "web_doc",
            "kept_blocks": valid_ids[:10],  # 10/20 = 50% >= 45% anti-cheating cliff
            "relevance": "high",
            "key_facts": [],
            "missing_info": None,
        }
    )

    r_all = score_single_completion(
        all_hop_plus_safety, valid_ids, gold, is_negative=False, gold_state="high", reward_profile="recall_rlvr"
    )
    r_drop = score_single_completion(
        dropped_one_hop, valid_ids, gold, is_negative=False, gold_state="high", reward_profile="recall_rlvr"
    )
    r_cheat = score_single_completion(
        keep_too_much, valid_ids, gold, is_negative=False, gold_state="high", reward_profile="recall_rlvr"
    )

    assert r_all["total"] - r_drop["total"] > 0.20
    assert r_all["recall"] == pytest.approx(0.55, abs=1e-4)
    assert r_drop["recall"] < 0.30
    assert r_cheat["compress"] == 0.0

    # Overclaiming `high` on a `partial` sample must incur -0.20 state penalty
    overclaim_pred = json.dumps(
        {
            "modality": "json_api",
            "kept_blocks": ["B002", "B007"],
            "relevance": "high",
            "key_facts": [],
            "missing_info": None,
        }
    )
    honest_partial = json.dumps(
        {
            "modality": "json_api",
            "kept_blocks": ["B002", "B007"],
            "relevance": "partial",
            "key_facts": [],
            "missing_info": "missing quota",
        }
    )
    r_ov = score_single_completion(
        overclaim_pred, valid_ids, ["B002", "B007"], is_negative=False, gold_state="partial", reward_profile="recall_rlvr"
    )
    r_ok = score_single_completion(
        honest_partial, valid_ids, ["B002", "B007"], is_negative=False, gold_state="partial", reward_profile="recall_rlvr"
    )
    assert r_ov["state"] == pytest.approx(-0.20, abs=1e-4)
    assert r_ok["total"] - r_ov["total"] == pytest.approx(0.35, abs=1e-4)
