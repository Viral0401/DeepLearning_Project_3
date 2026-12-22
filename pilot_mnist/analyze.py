"""Recompute metrics from individual test predictions and make figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from run import exposures, json, load, np, out, stamp, torch

rows = []
for f in sorted(out.glob("*.json")):
    r = json.loads(f.read_text())
    a = np.load(f.with_suffix(".npz"))
    assert len(a["y"]) == 10000 and (a["wrong"] != a["y"]).all()
    assert np.array_equal([e[0] for e in r["curve"]], exposures(r["method"]))
    for k, b in [
        ("aligned", "y"),
        ("absent", "y"),
        ("conflict", "y"),
        ("random", "y"),
        ("conflict", "wrong"),
        ("conflict", "absent"),
    ]:
        v = 100 * (a[k] == a[b]).mean()
        assert (
            abs(v - {"wrong": r["follow"], "absent": 100 - r["flip"], "y": r[k]}[b])
            < 1e-6
        )
    r["lost"] = 100 * ((a["absent"] == a["y"]) & (a["conflict"] == a["wrong"])).mean()
    rows.append(r)
df = pd.DataFrame(rows)
metrics = ["aligned", "absent", "random", "conflict", "follow", "flip", "lost"]
keys = ["dataset", "arch", "p", "size", "method"]
assert (
    len(df) == 96
    and df.groupby(keys).seed.apply(lambda x: sorted(x) == [11, 22, 33]).all()
)
df.drop(columns="curve").to_csv(out / "runs.csv", index=False)
tab = df.groupby(keys)[metrics].agg(["mean", "std"])
tab.to_csv(out / "summary.csv")
print(df.groupby(keys)[metrics].mean().round(2).to_string())
print(tab.conflict.round(2))
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.edgecolor": "#9babb8",
        "text.color": "#112d44",
    }
)
colors = ["#bb5134", "#097c78", "#6454b0", "#2171b5", "#747b83"]
methods = ["always", "fixed", "fade", "reverse", "clean"]
labels = ["Always", "Fixed", "Fade out", "Fade in", "Never"]
base = df.query("arch=='cnn' and dataset=='mnist'")


def finish(fig, name):
    fig.tight_layout(h_pad=2.1)
    fig.savefig(out / (name + ".png"), dpi=190)
    plt.close(fig)


fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for ax, key, sub, title in zip(
    axs,
    ["p", "size"],
    [base.query("size==4"), base.query("p==100")],
    ["Training agreement (%)", "Patch side (pixels)"],
):
    for col, color in zip(metrics[:4], colors):
        g = sub.query("method=='always'").groupby(key)[col]
        ax.errorbar(
            g.mean().index,
            g.mean(),
            yerr=g.std(),
            color=color,
            label=col.capitalize(),
            marker="o",
            capsize=3,
        )
    ax.set(ylim=(0, 105), xlabel=title, xticks=g.mean().index)
    ax.grid(axis="y", alpha=0.2)
axs[0].legend(ncol=2, fontsize=8, loc="lower left")
axs[0].set_ylabel("Test accuracy (%)")
finish(fig, "sweeps")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.45))
for m, c, l in zip(methods, colors, labels):
    t = np.array(base.query("p==100 and size==4 and method==@m").curve.tolist())
    for ax, j in zip(axs, [0, 3]):
        ax.plot(
            range(1, 8),
            t[:, :, j].mean(0) / (80 if j == 0 else 1),
            color=c,
            label=l,
            marker=".",
        )
        ax.set(xlabel="Epoch", ylim=(-4, 104))
        ax.grid(alpha=0.2)
axs[0].set_ylabel("Training images with patch (%)")
axs[1].set_ylabel("Conflict validation accuracy (%)")
axs[1].legend(fontsize=8, ncol=2, loc="lower right")
finish(fig, "curves")
a = np.load(out / "mnist_11_always_100_4_cnn.npz")
b = np.load(out / "mnist_11_reverse_100_4_cnn.npz")
(_, _), _, (x, y) = load("mnist")
assert np.array_equal(y.cpu().numpy(), a["y"])
fig, axs = plt.subplots(2, 4, figsize=(8.4, 4.6))
for i, k in enumerate([True, False]):
    ok = (
        (a["absent"] == a["y"])
        & (a["conflict"] == a["wrong"])
        & (a["confidence"] > 0.95)
        & ((b["conflict"] == a["y"]) == k)
    )
    for ax, j in zip(axs[i], np.flatnonzero(ok)[:4]):
        img = stamp(x[j : j + 1], torch.tensor([a["wrong"][j]]), 4)[0]
        ax.imshow(img.cpu().permute(1, 2, 0), interpolation="nearest")
        ax.set_title(f"True {a['y'][j]}   /   cue {a['wrong'][j]}", fontsize=10)
        ax.set_xlabel(
            f"Always {a['conflict'][j]}   ·   Fade in {b['conflict'][j]}", fontsize=9
        )
        ax.set(xticks=[], yticks=[])
finish(fig, "errors")
fig, axs = plt.subplots(1, 4, figsize=(8, 1.85))
j = 0
for ax, title, cue in zip(
    axs,
    ["Absent", "Aligned", "Random", "Conflict"],
    [None, y[j].item(), np.random.default_rng(71).integers(0, 10), a["wrong"][j]],
):
    z = x[j : j + 1] if cue is None else stamp(x[j : j + 1], torch.tensor([cue]), 4)
    ax.imshow(z[0].cpu().permute(1, 2, 0), interpolation="nearest")
    ax.set_title(title + ("" if cue is None else f" ({cue})"))
    ax.axis("off")
finish(fig, "conditions")
