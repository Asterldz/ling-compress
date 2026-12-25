"""Unit tests covering 3-modality lossless chunking, strict JSON schema, reconstruction, and GRPO rewards."""

from __future__ import annotations

import json

import pytest

from ling_compress.chunkers import (
    chunk_code_log,
    chunk_document,
    chunk_json_api,
    chunk_web_doc,
    detect_modality,
)
from ling_compress.rewards import grpo_reward_func, score_single_completion
from ling_compress.schema import (
    CompressorOutput,
    parse_compressor_output,
    reconstruct_context,
)


def test_code_log_chunker_is_100_percent_lossless():
    raw = (
        "=== FILE: src/auth.py ===\n"
        "def verify_expiry(exp_ts, now_ts):\n"
        "    if now_ts >= exp_ts:\n"
        "        raise TokenExpiredError('expired')\n"
        "    return True\n\n"
        "=== FILE: tests/test_auth.py ===\n"
        "def test_ok():\n"
        "    assert verify_expiry(200, 100) is True\n"
    )
    blocks = chunk_code_log(raw, max_lines=4)
    assert len(blocks) >= 2
    # Joining all untouched block texts must reproduce the exact original string byte-for-byte
    assert "".join(b.text for b in blocks) == raw
    assert blocks[0].block_id == "B001"
    assert "src/auth.py" in blocks[0].label


def test_web_doc_chunker_is_100_percent_lossless():
    raw = (
        "## Overview\n\n"
        "First paragraph explaining architecture and linear attention.\n\n"
        "## Rate Limits\n\n"
        "Enterprise v3 allows 6,000 RPM sustained and 12,000 RPM burst.\n\n"
        "## Long Paragraph\n\n" + ("Sentence about latency and memory efficiency. " * 40)
    )
    blocks = chunk_web_doc(raw, target_chars=200, max_chars=400)
    assert len(blocks) >= 4
    assert "".join(b.text for b in blocks) == raw
    assert any("Rate Limits" in b.label for b in blocks)


def test_json_api_chunker_handles_nested_and_malformed():
    payload = {
        "cluster": "prod-eu",
        "pods": [{"name": f"svc-{i}", "status": "Running", "restarts": i} for i in range(40)],
    }
    raw = json.dumps(payload, indent=2)
    blocks = chunk_json_api(raw, max_chars=350)
    assert len(blocks) > 3
    assert all(b.modality == "json_api" for b in blocks)
    assert any("$.pods" in b.label for b in blocks)
    # Every block must be a byte-exact slice of the original raw JSON string
    for b in blocks:
        assert raw[b.char_start : b.char_end] == b.text

    # Malformed truncated JSON should degrade gracefully without crashing
    broken = '{"pods": [{"name": "svc-1", "status": "CrashLoop'
    fallback_blocks = chunk_json_api(broken)
    assert len(fallback_blocks) == 1
    assert fallback_blocks[0].text == broken


def test_modality_auto_detection():
    assert detect_modality('{"a": 1, "b": [2, 3]}') == "json_api"
    assert detect_modality("Traceback (most recent call last):\ndef foo():\n    pass") == "code_log"
    assert detect_modality("## Release Notes\n\nThis quarter brings faster responses.") == "web_doc"


def test_schema_parsing_and_refusal_rules():
    valid_ids = ["B001", "B002", "B003"]

    # Strict valid output
    good = json.dumps(
        {
            "modality": "code_log",
            "relevance": "high",
            "kept_blocks": ["B002", "B002"],
            "key_facts": ["B002 shows TokenExpiredError"],
            "missing_info": None,
        }
    )
    res = parse_compressor_output(good, valid_ids)
    assert res.is_fully_compliant is True
    assert res.output is not None
    assert res.output.kept_blocks == ["B002"]  # deduplicated

    # Markdown fence breaks strict_json_only
    fenced = f"```json\n{good}\n```"
    res_fenced = parse_compressor_output(fenced, valid_ids)
    assert res_fenced.is_schema_valid is True
    assert res_fenced.strict_json_only is False
    assert res_fenced.is_fully_compliant is False

    # Out-of-bounds hallucinated ID
    oob = json.dumps(
        {
            "modality": "code_log",
            "relevance": "high",
            "kept_blocks": ["B002", "B999"],
            "key_facts": ["B002 fact"],
            "missing_info": None,
        }
    )
    res_oob = parse_compressor_output(oob, valid_ids)
    assert res_oob.out_of_bounds_ids == ["B999"]
    assert res_oob.is_fully_compliant is False

    # Refusal with non-empty kept_blocks must fail schema validation
    bad_refusal = json.dumps(
        {
            "modality": "web_doc",
            "relevance": "none",
            "kept_blocks": ["B001"],
            "key_facts": [],
            "missing_info": "none",
        }
    )
    res_bad = parse_compressor_output(bad_refusal, valid_ids)
    assert res_bad.is_schema_valid is False


def test_reconstruct_context_preserves_document_order_and_refusal():
    raw = "## Sec A\n\nAlpha detail.\n\n## Sec B\n\nBeta detail.\n\n## Sec C\n\nGamma detail.\n"
    blocks = chunk_document(raw, modality="web_doc")
    assert len(blocks) >= 2

    out = CompressorOutput(
        modality="web_doc",
        relevance="high",
        kept_blocks=[blocks[-1].block_id, blocks[0].block_id],  # intentionally reversed
        key_facts=["First and last sections retained"],
    )
    reconstructed, stats = reconstruct_context(blocks, out)
    assert reconstructed.index(blocks[0].block_id) < reconstructed.index(blocks[-1].block_id)
    assert stats["kept_block_count"] == 2.0

    refusal = CompressorOutput(
        modality="web_doc",
        relevance="none",
        kept_blocks=[],
        key_facts=[],
        missing_info="无相关条款",
    )
    ref_text, ref_stats = reconstruct_context(blocks, refusal)
    assert "relevance=none" in ref_text
    assert ref_stats["kept_block_count"] == 0.0


def test_grpo_verifiable_reward_anti_cheating_and_refusal():
    valid_ids = [f"B{i:03d}" for i in range(1, 21)]  # 20 blocks
    gold = ["B004", "B017"]

    # 1. Exact perfect prediction -> 1.0
    perfect = json.dumps(
        {
            "modality": "code_log",
            "relevance": "high",
            "kept_blocks": ["B004", "B017"],
            "key_facts": ["B004 + B017"],
            "missing_info": None,
        }
    )
    r_perf = score_single_completion(perfect, valid_ids, gold, is_negative=False)
    assert r_perf["total"] == pytest.approx(1.0)

    # 2. Lazy keep-all cheat -> compression reward drops to 0.0
    lazy = json.dumps(
        {
            "modality": "code_log",
            "relevance": "high",
            "kept_blocks": valid_ids,
            "key_facts": ["all"],
            "missing_info": None,
        }
    )
    r_lazy = score_single_completion(lazy, valid_ids, gold, is_negative=False)
    assert r_lazy["compress"] == 0.0
    assert r_lazy["total"] < r_perf["total"]

    # 3. Correct refusal on all-noise negative sample -> 1.0
    refusal = json.dumps(
        {
            "modality": "web_doc",
            "relevance": "none",
            "kept_blocks": [],
            "key_facts": [],
            "missing_info": "all noise",
        }
    )
    r_ref = score_single_completion(refusal, valid_ids, [], is_negative=True)
    assert r_ref["total"] == pytest.approx(1.0)

    # 4. Batch TRL GRPO interface compatibility
    scores = grpo_reward_func(
        completions=[perfect, lazy, "not valid json"],
        valid_block_ids=[valid_ids, valid_ids, valid_ids],
        gold_blocks=[gold, gold, gold],
        is_negative=[False, False, False],
    )
    assert len(scores) == 3
    assert scores[0] > scores[1] > scores[2]
