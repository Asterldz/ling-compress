"""Unit tests for LongBench & RULER loaders and official deterministic scoring functions."""

from __future__ import annotations

import json
from pathlib import Path

from eval.eval_public_benchmarks import (
    answer_survival_score,
    code_sim_score,
    qa_f1_score,
    ruler_match_score,
)
from eval.prepare_public_benchmarks import convert_longbench_record, prepare_ruler_local


def test_official_longbench_and_ruler_metrics():
    # QA F1 normalization (case, punctuation, articles)
    assert qa_f1_score("The Eiffel Tower.", ["Eiffel Tower"]) == 1.0
    assert qa_f1_score("wrong answer", ["Eiffel Tower"]) == 0.0

    # Code similarity ignores markdown fences and comments
    pred_code = "```python\n# next line\nreturn user.is_active\n```"
    assert code_sim_score(pred_code, ["return user.is_active"]) == 1.0

    # RULER multi-variable recall
    assert ruler_match_score("Variables are VAR_A1_0 and VAR_B2_1.", ["VAR_A1_0", "VAR_B2_1"]) == 1.0
    assert ruler_match_score("Only VAR_A1_0 found.", ["VAR_A1_0", "VAR_B2_1"]) == 0.5

    # Zero-cost Answer Survival check
    assert answer_survival_score("... magic number is 9912345 ...", ["9912345"], benchmark="ruler") == 1.0
    assert answer_survival_score("... irrelevant ...", ["9912345"], benchmark="ruler") == 0.0


def test_longbench_converter_maps_modalities_and_gold_blocks():
    raw = {
        "context": "## Doc 1\n\nNoise text.\n\n## Doc 2\n\nAnt Group released Ling-3.0-tiny under MIT license.\n",
        "input": "Which license is Ling-3.0-tiny released under?",
        "answers": ["MIT license", "MIT"],
    }
    rec = convert_longbench_record(raw, subtask="hotpotqa", idx=1)
    assert rec["benchmark"] == "longbench"
    assert rec["modality"] == "web_doc"
    assert rec["gold_answers"] == ["MIT license", "MIT"]
    assert len(rec["gold_blocks"]) >= 1
    assert rec["messages"][0]["role"] == "system"
    assert rec["messages"][1]["role"] == "user"


def test_local_ruler_generator_produces_valid_multilength_suite(tmp_path: Path):
    out_file = tmp_path / "ruler_test.jsonl"
    counts = prepare_ruler_local(lengths=[2000, 4500], per_length_per_task=2, output_path=out_file, seed=7)
    assert counts == {
        "niah_multikey_2000": 2,
        "vt_2000": 2,
        "niah_multikey_4500": 2,
        "vt_4500": 2,
    }

    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 8
    for r in rows:
        assert r["benchmark"] == "ruler"
        assert len(r["gold_blocks"]) >= 1
        assert set(r["gold_blocks"]).issubset(set(r["valid_block_ids"]))
        # Every gold answer must appear in the raw text
        assert answer_survival_score(r["raw_text"], r["gold_answers"], benchmark="ruler") == 1.0
