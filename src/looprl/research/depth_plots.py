"""Figures derived from the measured cells of a checkpoint-depth sweep."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def pareto_frontier(rows: Sequence[Mapping[str, Any]], cost: str) -> list[Mapping[str, Any]]:
    """Return points undominated in lower cost and higher accuracy."""
    points = sorted(
        (r for r in rows if r[cost] is not None), key=lambda r: (r[cost], -r["accuracy"])
    )
    frontier = []
    for row in points:
        if not frontier or row["accuracy"] > frontier[-1]["accuracy"]:
            frontier.append(row)
    return frontier


def plot_depth_sweep(rows: Sequence[Mapping[str, Any]], out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    for dataset, dataset_rows in by_dataset.items():
        for key, label, group in (
            ("test_loops", "Test loop count", "step"),
            ("step", "Training update", "test_loops"),
            ("training_flops", "Estimated training FLOPs", "test_loops"),
            ("inference_flops", "Estimated inference FLOPs", "step"),
        ):
            series = defaultdict(list)
            for row in dataset_rows:
                if row[key] is not None:
                    series[row["damping_mode"], row[group]].append(row)
            if not series:
                continue
            fig, ax = plt.subplots(figsize=(6.2, 3.8), layout="constrained")
            for (mode, group_id), my_rows in sorted(series.items()):
                line = sorted(my_rows, key=lambda r: r[key])
                key_label = "step" if group == "step" else "K"
                ax.plot(
                    [r[key] for r in line],
                    [100 * r["accuracy"] for r in line],
                    "o-",
                    markersize=3,
                    label=f"{mode}, {key_label}={group_id}",
                )
            ax.set(xlabel=label, ylabel="Greedy accuracy (%)", title=dataset)
            ax.legend(fontsize=6, ncols=2, frameon=False)
            fig.savefig(out / f"{dataset}_accuracy_{key}.pdf")
            plt.close(fig)

        for mode in sorted({row["damping_mode"] for row in dataset_rows}):
            cells = [r for r in dataset_rows if r["damping_mode"] == mode]
            steps = sorted({r["step"] for r in cells})
            depths = sorted({r["test_loops"] for r in cells})
            matrix = np.full((len(steps), len(depths)), np.nan)
            for row in cells:
                matrix[steps.index(row["step"]), depths.index(row["test_loops"])] = (
                    100 * row["accuracy"]
                )
            fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
            im = ax.imshow(matrix, vmin=0, vmax=100, aspect="auto", cmap="cividis")
            ax.set(xlabel="Test loop count", ylabel="Training update", title=f"{dataset} · {mode}")
            ax.set_xticks(range(len(depths)), depths)
            ax.set_yticks(range(len(steps)), steps)
            fig.colorbar(im, label="Greedy accuracy (%)")
            fig.savefig(out / f"{dataset}_{mode}_heatmap.pdf")
            plt.close(fig)

        for cost, label in (
            ("generation_seconds", "Generation time (s)"),
            ("peak_allocated_bytes", "Peak allocated memory (GiB)"),
        ):
            points = [r for r in dataset_rows if r[cost] is not None]
            if not points:
                continue
            frontier = pareto_frontier(points, cost)
            unit = 1024**3 if cost == "peak_allocated_bytes" else 1
            fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
            ax.scatter(
                [r[cost] / unit for r in points],
                [100 * r["accuracy"] for r in points],
                color="#687582",
                alpha=0.65,
                s=16,
            )
            ax.plot(
                [r[cost] / unit for r in frontier],
                [100 * r["accuracy"] for r in frontier],
                "o-",
                color="#17647a",
                label="Pareto frontier",
                markersize=4,
            )
            ax.set(xlabel=label, ylabel="Greedy accuracy (%)", title=dataset)
            ax.legend(frameon=False)
            fig.savefig(out / f"{dataset}_{cost}_pareto.pdf")
            plt.close(fig)
