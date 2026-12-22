"""Stratify the sampled conflicts by circular distance in the ten-color palette."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "extra")
rows = []
for source, root, seeds in [
    ("Original", Path("results"), [11, 22, 33]),
    ("Additional", folder, range(44, 144, 11)),
]:
    for seed in seeds:
        for method in ("fade", "reverse", "early", "late"):
            with np.load(root / f"mnist_{seed}_{method}_100_4_cnn.npz") as a:
                offset = (a["wrong"].astype(int) - a["y"]) % 10
                distance = np.minimum(offset, 10 - offset)
                assert np.all((distance >= 1) & (distance <= 5))
                for step in range(1, 6):
                    mask = distance == step
                    rows.append(
                        dict(
                            source=source,
                            seed=seed,
                            method=method,
                            distance=step,
                            count=int(mask.sum()),
                            accuracy=100 * (a["conflict"][mask] == a["y"][mask]).mean(),
                        )
                    )
data = pd.DataFrame(rows)
data.to_csv(folder / "hue.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, layout="constrained")
for ax, source, title in zip(
    axes, ("Original", "Additional"), ("Original 3 seeds", "10 new seeds")
):
    for policy, label, color, marker in [
        ("fade", "Fade out", "#ad4c28", "o"),
        ("reverse", "Fade in", "#076b70", "s"),
    ]:
        scores = (
            data.query("source == @source and method == @policy")
            .groupby("distance")
            .accuracy
        )
        avg = scores.mean()
        ax.errorbar(
            avg.index,
            avg,
            yerr=scores.std(),
            label=label,
            color=color,
            marker=marker,
            capsize=3,
            linewidth=2,
        )
    ax.set(
        title=title,
        xticks=range(1, 6),
        ylim=(0, 105),
        xlabel="Hue distance (36° steps)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Conflict accuracy (%)")
axes[0].legend(frameon=False, loc="lower left")
fig.savefig(folder / "hue.png", dpi=200)
print(data.groupby(["source", "method", "distance"]).accuracy.mean().unstack().round(2))
