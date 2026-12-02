"""Compare saved per-problem greedy generations without rerunning a model."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_BOX = re.compile(r"\\boxed\s*\{")
_WORD = re.compile(r"\w+|[^\w\s]")
_FAILURES = {"timeout", "error", "gold_parse_failure", "parse_failure"}


@dataclass(frozen=True)
class Response:
    correct: bool
    tokens: int
    finish: str
    status: str
    text: str


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_responses(path: Path) -> dict[str, Response]:
    responses = {}
    for row in read_jsonl(path):
        item = row["id"]
        if not isinstance(item, str) or not item or item in responses:
            raise ValueError(f"Invalid or duplicate item ID {item!r} in {path}")
        columns = [
            row[k] for k in ("correct", "lengths", "finish_reason", "statuses", "completions")
        ]
        if row.get("n") != 1 or any(len(col) != 1 for col in columns):
            raise ValueError(f"Expected one saved generation per item: {item}")
        correct, length, finish, status, text = (values[0] for values in columns)
        if correct not in (0, 1) or type(length) is not int or length < 0:
            raise ValueError(f"Invalid correctness or token count for {item}")
        responses[item] = Response(bool(correct), length, finish, status, text)
    if not responses:
        raise ValueError(f"Empty per-problem results: {path}")
    return responses


def _quantile(values: Sequence[float], p: float) -> float:
    index = p * (len(values) - 1)
    lower = int(index)
    return values[lower] + (index - lower) * (values[math.ceil(index)] - values[lower])


def paired_statistics(
    left: Sequence[Response], right: Sequence[Response], *, draws: int = 10000, seed: int = 42
) -> dict[str, Any]:
    """Question-level resampling conditional on this pair of fixed checkpoints."""
    if not left or len(left) != len(right) or draws < 0:
        raise ValueError("Use an aligned, nonempty pair and a nonnegative bootstrap size")
    transitions = Counter((a.correct, b.correct) for a, b in zip(left, right, strict=True))
    losses, wins = transitions[True, False], transitions[False, True]
    n = len(left)
    discordant = wins + losses
    p = min(
        1.0,
        2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / (2**discordant),
    )
    interval = None
    if draws:
        rng = random.Random(seed)
        if discordant:
            weights = (losses, n - discordant, wins)
            values = sorted(
                100 * sum(rng.choices((-1, 0, 1), weights, k=n)) / n for _ in range(draws)
            )
            interval = [_quantile(values, p) for p in (0.025, 0.975)]
        else:
            interval = [0.0, 0.0]
    return {
        "n": n,
        "left_accuracy": (transitions[True, True] + losses) / n,
        "right_accuracy": (transitions[True, True] + wins) / n,
        "right_minus_left_pp": 100 * (wins - losses) / n,
        "transitions": {
            "correct_to_correct": transitions[True, True],
            "correct_to_incorrect": losses,
            "incorrect_to_correct": wins,
            "incorrect_to_incorrect": transitions[False, False],
        },
        "paired_bootstrap_95_ci_pp": interval,
        "mcnemar_exact_p": p,
        "matched_odds_ratio": wins / losses if losses else None,
        "discordant_right_win_rate": wins / discordant if discordant else None,
    }


def _repeat_rate(text: str) -> float:
    tokens = _WORD.findall(text.casefold())
    trigrams = list(zip(tokens, tokens[1:], tokens[2:]))
    return 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0


def describe(rows: Sequence[Response]) -> dict[str, Any]:
    lengths = sorted(row.tokens for row in rows)
    successful = [row.tokens for row in rows if row.correct]
    failed = [row.tokens for row in rows if not row.correct]
    n = len(rows)
    return {
        "mean_generated_tokens": statistics.fmean(lengths),
        "median_generated_tokens": statistics.median(lengths),
        "p90_generated_tokens": _quantile(lengths, 0.9),
        "correct_mean_tokens": statistics.fmean(successful) if successful else None,
        "incorrect_mean_tokens": statistics.fmean(failed) if failed else None,
        "truncated_rate": sum(row.finish == "length" for row in rows) / n,
        "boxed_answer_rate": sum(bool(_BOX.search(row.text)) for row in rows) / n,
        "mean_repeated_text_trigram_rate": statistics.fmean(_repeat_rate(row.text) for row in rows),
        "verifier_failure_rate": sum(row.status in _FAILURES for row in rows) / n,
        "verifier_status_counts": dict(Counter(row.status for row in rows)),
    }


def compare(
    left: Mapping[str, Response],
    right: Mapping[str, Response],
    labels: Mapping[str, Mapping[str, Any]],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    if set(left) != set(right):
        raise ValueError(
            f"ID mismatch: {len(left.keys() - right.keys())} left-only and "
            f"{len(right.keys() - left.keys())} right-only"
        )
    if labels and set(left) - labels.keys():
        raise ValueError("Metadata is missing for part of this evaluation set")
    ids = list(left)
    a, b = [left[key] for key in ids], [right[key] for key in ids]
    result = paired_statistics(a, b, draws=draws, seed=seed)
    result["identical_input_order"] = ids == list(right)
    result["behavior"] = {"left": describe(a), "right": describe(b)}
    strata: dict[str, Any] = {}
    for field in ("source", "difficulty", "subject", "base_correct"):
        groups = defaultdict(list)
        for key in ids:
            value = labels.get(key, {}).get(field)
            if value is not None:
                groups[str(value)].append(key)
        if len(groups) > 1:
            strata[field] = {
                value: paired_statistics([left[k] for k in keys], [right[k] for k in keys], draws=0)
                for value, keys in sorted(groups.items())
            }
    result["strata_descriptive"] = strata
    return result


def summarize_seeds(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate independent trained pairs at the run level, without pooling questions."""
    by_seed = {row["training_seed"]: row["right_minus_left_pp"] for row in pairs}
    if not by_seed or len(by_seed) != len(pairs):
        raise ValueError("Expected one matched checkpoint pair per distinct training seed")
    values = list(by_seed.values())
    return {
        "runs": len(values),
        "mean_delta_pp": statistics.fmean(values),
        "sample_sd_pp": statistics.stdev(values) if len(values) > 1 else None,
        "delta_pp_by_seed": by_seed,
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_plan(plan: Path, out: Path) -> list[dict[str, Any]]:
    config = json.loads(plan.read_text(encoding="utf-8"))
    results = []
    for contrast in config["contrasts"]:
        left, right = (plan.parent / contrast[key] for key in ("left", "right"))
        labels = None if "labels" not in contrast else plan.parent / contrast["labels"]
        metadata = {} if labels is None else {x["id"]: x for x in read_jsonl(labels)}
        if base := contrast.get("base"):
            for key, row in load_responses(plan.parent / base).items():
                metadata.setdefault(key, {})["base_correct"] = row.correct
        study = compare(
            load_responses(left),
            load_responses(right),
            metadata,
            draws=config.get("draws", 10000),
            seed=config.get("bootstrap_seed", 42),
        )
        study.update({k: contrast[k] for k in ("name", "dataset", "basis", "training_seed")})
        study["sha256"] = {"left": _digest(left), "right": _digest(right)}
        if labels is not None:
            study["sha256"]["labels"] = _digest(labels)
        results.append(study)
    out.mkdir(parents=True, exist_ok=True)
    (out / "paired_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def plot_comparisons(results: Sequence[Mapping[str, Any]], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 0.5 * len(results) + 1.2), layout="constrained")
    for y, row in enumerate(reversed(results)):
        effect, bounds = row["right_minus_left_pp"], row["paired_bootstrap_95_ci_pp"]
        if bounds is not None:
            ax.hlines(y, *bounds, color="#17647a", linewidth=1.9)
        ax.scatter(effect, y, color="#17647a", s=31, zorder=3)
    ax.axvline(0, color="#626975", linewidth=0.8, linestyle="--")
    ax.set_yticks(range(len(results)), [f"{r['name']} · {r['dataset']}" for r in reversed(results)])
    ax.set_xlabel("Paired accuracy difference (percentage points)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(out / "paired_accuracy.pdf")
    fig.savefig(out / "paired_accuracy.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    rows = run_plan(args.plan, args.output)
    if args.plot:
        plot_comparisons(rows, args.output)


if __name__ == "__main__":
    main()
