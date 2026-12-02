import json

import pytest

from looprl.research.paired import (
    Response,
    compare,
    load_responses,
    paired_statistics,
    summarize_seeds,
)


def row(correct):
    return Response(
        correct,
        4 if correct else 20,
        "eos" if correct else "length",
        "correct" if correct else "parse_failure",
        "x x x x" if correct else "",
    )


def test_transition_sign_mcnemar_and_bootstrap():
    left = [row(x) for x in [True, True, False, False, False, False]]
    right = [row(x) for x in [True, False, True, True, True, False]]
    result = paired_statistics(left, right, draws=100, seed=3)
    assert list(result["transitions"].values()) == [1, 1, 3, 1]
    assert result["right_minus_left_pp"] == pytest.approx(100 / 3)
    assert result["mcnemar_exact_p"] == 0.625
    assert result["matched_odds_ratio"] == 3
    assert result == paired_statistics(left, right, draws=100, seed=3)


def test_align_by_id_and_keep_difficulty_descriptive():
    left = {"a": row(True), "b": row(False)}
    right = {"b": row(True), "a": row(False)}
    result = compare(left, right, {"a": {"difficulty": 1}, "b": {"difficulty": 2}}, draws=0)
    assert not result["identical_input_order"]
    assert result["transitions"]["correct_to_incorrect"] == 1
    assert result["strata_descriptive"]["difficulty"]["2"]["right_minus_left_pp"] == 100
    assert result["behavior"]["left"]["correct_mean_tokens"] == 4
    assert result["behavior"]["left"]["verifier_failure_rate"] == 0.5
    with pytest.raises(ValueError, match="ID mismatch"):
        compare(left, {"a": row(True)}, {}, draws=0)


def test_per_problem_requires_unique_ids_and_one_generation(tmp_path):
    data = {
        "id": "a",
        "n": 1,
        "correct": [1],
        "lengths": [4],
        "finish_reason": ["eos"],
        "statuses": ["correct"],
        "completions": ["text"],
    }
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    assert load_responses(path)["a"].correct
    path.write_text((json.dumps(data) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_responses(path)


def test_seed_aggregation_uses_run_level_deltas():
    rows = [
        {"training_seed": 1, "right_minus_left_pp": 2},
        {"training_seed": 2, "right_minus_left_pp": -4},
    ]
    assert summarize_seeds(rows)["mean_delta_pp"] == -1
    with pytest.raises(ValueError, match="distinct"):
        summarize_seeds([rows[0]] * 2)
