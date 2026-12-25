"""Tests for the production multi-hop real dataset builder and zero-leakage filtering."""

from __future__ import annotations

import json
import random
import sysconfig
from pathlib import Path

from data_pipeline.build_real_dataset import (
    build_multihop_json_samples,
    build_real_code_log_samples,
    load_excluded_queries,
)
from ling_compress.schema import parse_compressor_output


def test_real_ast_code_log_builder_produces_valid_multihop_and_hard_negatives():
    rng = random.Random(123)
    stdlib_dir = Path(sysconfig.get_path("stdlib"))
    repos = [Path("src"), stdlib_dir / "json", stdlib_dir / "urllib"]

    recs = build_real_code_log_samples(
        num_samples=8,
        lengths=[2000, 3500],
        negative_ratio=0.35,
        repo_roots=repos,
        rng=rng,
    )
    assert len(recs) == 8
    has_pos = any(not r["is_negative"] for r in recs)
    has_neg = any(r["is_negative"] for r in recs)
    assert has_pos and has_neg

    for rec in recs:
        assert rec["modality"] == "code_log"
        parsed = parse_compressor_output(rec["messages"][-1]["content"], rec["valid_block_ids"])
        assert parsed.is_fully_compliant is True
        if rec["is_negative"]:
            assert parsed.output is not None and parsed.output.relevance == "none"
            assert rec["gold_blocks"] == []
        else:
            assert len(rec["gold_blocks"]) >= 1


def test_multihop_json_api_builder_creates_three_hop_joins_and_negatives():
    rng = random.Random(456)
    recs = build_multihop_json_samples(
        num_samples=8,
        lengths=[2200, 3600],
        negative_ratio=0.35,
        rng=rng,
    )
    assert len(recs) == 8
    pos_recs = [r for r in recs if not r["is_negative"]]
    neg_recs = [r for r in recs if r["is_negative"]]
    assert pos_recs and neg_recs

    for rec in pos_recs:
        # 3-hop relational join: high spans 3 blocks, partial drops hop3 (2 blocks)
        expected_min = 3 if rec["gold_state"] == "high" else 2
        assert len(rec["gold_blocks"]) >= expected_min
        parsed = parse_compressor_output(rec["messages"][-1]["content"], rec["valid_block_ids"])
        assert parsed.is_fully_compliant is True

    for rec in neg_recs:
        parsed = parse_compressor_output(rec["messages"][-1]["content"], rec["valid_block_ids"])
        assert parsed.is_fully_compliant is True
        assert parsed.output is not None and parsed.output.relevance == "none"


def test_zero_leakage_query_exclusion(tmp_path: Path):
    held_out = tmp_path / "longbench.jsonl"
    held_out.write_text(
        json.dumps({"query": "  Which Model Uses   KDA? "}) + "\n",
        encoding="utf-8",
    )
    excluded = load_excluded_queries([held_out])
    assert "which model uses kda?" in excluded
