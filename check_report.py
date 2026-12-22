"""Recalculate the numbers in the report from the saved per-run results. No GPU or dataset needed.

    python check_report.py

Prints every table and paired comparison, and exits with an error if a value quoted in
the report does not match the data in results/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(__file__).parent / "results"
errors = []


def check(label, value, quoted, digits=1):
    ok = abs(value - quoted) <= 0.5 * 10**-digits + 1e-6
    if not ok:
        errors.append(f"{label}: data {value:.3f}, report {quoted}")
    return ok


def paired(x, y):
    """Mean within-seed difference x - y, 95% Student-t interval, wins, number of seeds."""
    d = (x - y).dropna()
    half = stats.t.ppf(0.975, len(d) - 1) * d.std() / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half, int((d > 0).sum()), len(d)


wb = pd.read_csv(RESULTS / "waterbirds_runs.csv")
celeba = pd.read_csv(RESULTS / "celeba_runs.csv")
dfr18 = pd.read_csv(RESULTS / "waterbirds_dfr_resnet18.csv")
dfr50 = pd.read_csv(RESULTS / "waterbirds_dfr_resnet50.csv")
epochs = pd.read_csv(RESULTS / "waterbirds_checkpoints.csv")


def runs(exp, name, metric="worst", budget=0.2):
    f = wb[(wb.exp == exp) & (wb["name"] == name) & np.isclose(wb.budget, budget)]
    return f.set_index("seed")[metric]


def pick(frame, name, metric="worst"):
    return frame[frame["name"] == name].set_index("seed")[metric]


def at(lr, rule, name, metric="worst"):
    return pick(epochs[(epochs.lr == lr) & (epochs.rule == rule)], name, metric)


# Table 1: number of runs
sizes = wb.groupby("exp").size().to_dict() | {"celeba": len(celeba)}
expected = dict(main=60, budget=60, window=40, constant=60, cosine=70, freezebody=10, freezehead=10,
                r50=35, baseline=20, memory=45, celeba=30)
if sizes != expected:
    errors.append(f"run counts: {sizes}")
print(f"runs: {sum(sizes.values())} {sizes}")

# The repeated runs must equal the originals, otherwise they are not repeats.
for exp in ("constant", "memory"):
    for name in ("erm", "fixed", "early", "late", "fadeout", "fadein", "win3"):
        a, b = runs(exp, name), runs("window" if name == "win3" else "main", name)
        if len(a) and not np.allclose(a, b.loc[a.index]):
            print(f"note: {exp}/{name} differs from the original runs by up to {(a - b).abs().max():.2f}")

# Table 2 and the other means: (label, values, quoted mean, quoted SD or None)
means = []
for name, w18, s18, a18, d18, w50, s50, a50, d50 in [
    ("erm", 54.0, 3.2, 96.5, 87.2, 68.2, 1.7, 97.6, 90.4), ("early", 50.8, 3.9, 96.4, 86.9, 68.0, 4.1, 97.4, 90.3),
    ("fadeout", 55.2, 2.9, 96.5, 87.1, 70.2, 1.3, 97.5, 90.6), ("fixed", 58.2, 2.8, 96.5, 87.2, 72.4, 2.0, 97.6, 90.8),
    ("fadein", 59.3, 2.6, 96.5, 87.6, 71.7, 1.5, 97.7, 90.8), ("late", 62.3, 2.4, 96.6, 87.8, 74.4, 1.9, 97.9, 90.9),
    ("win3", 74.1, 1.9, 96.0, None, 83.3, 1.9, 97.1, 91.7),
]:
    exp = "window" if name == "win3" else "main"
    means += [(f"ResNet-18 {name}", runs(exp, name), w18, s18), (f"ResNet-18 {name} average", runs(exp, name, "avg"), a18, None),
              (f"ResNet-50 {name}", runs("r50", name), w50, s50), (f"ResNet-50 {name} average", runs("r50", name, "avg"), a50, None),
              (f"ResNet-50 {name} after DFR", pick(dfr50, name), d50, None)]
    if d18:
        means.append((f"ResNet-18 {name} after DFR", pick(dfr18, name), d18, None))
means += [("ERM average after DFR, ResNet-18", pick(dfr18, "erm", "avg"), 89.4, None),
          ("balanced", runs("baseline", "balanced"), 64.9, 2.8), ("group DRO", runs("baseline", "groupdro"), 65.1, 2.8),
          ("win0", runs("window", "win0"), 45.9, 2.6), ("win1", runs("window", "win1"), 47.5, 3.2), ("win2", runs("window", "win2"), 53.0, 3.8),
          ("last layer only", runs("freezebody", "win3"), 74.4, 2.1), ("last layer only, average", runs("freezebody", "win3", "avg"), 87.9, 0.6),
          ("backbone only", runs("freezehead", "win3"), 71.9, 1.1), ("backbone only, average", runs("freezehead", "win3", "avg"), 96.0, 0.1)]
for name, g in [("erm", (99.3, 76.6, 54.0, 92.8)), ("early", (99.4, 70.7, 50.8, 93.2)),
                ("fixed", (99.3, 79.9, 58.2, 92.2)), ("late", (99.2, 82.8, 62.3, 91.9))]:
    means += [(f"{name} group {k}", runs("main", name, f"g{k}"), v, None) for k, v in enumerate(g)]
for name, *v in [("erm", 54.0, 56.7, 52.1, 55.0), ("early", 50.8, 69.7, 56.2, 69.7), ("fadeout", 55.2, 70.8, 61.4, 70.9),
                 ("fixed", 58.2, 65.0, 59.3, 64.8), ("fadein", 59.3, 61.7, 55.6, 60.9), ("late", 62.3, 69.5, 66.1, 72.7),
                 ("win3", None, None, 75.5, 76.7)]:
    for q, (lr, rule) in zip(v, [("constant", "final"), ("constant", "selected"), ("cosine", "final"), ("cosine", "selected")]):
        if q:
            means.append((f"{lr} LR, {rule} epoch, {name}", at(lr, rule, name), q, None))
means += [("win3 average, cosine, final", at("cosine", "final", "win3", "avg"), 94.8, None),
          ("ERM average, cosine, final", at("cosine", "final", "erm", "avg"), 96.4, None)]
for name, w, s, d in [("erm", 41.8, 3.1, 83.4), ("win0", 33.2, 3.2, 79.8), ("early", 36.6, 4.0, 80.4),
                      ("fixed", 37.7, 3.7, 79.9), ("late", 42.0, 5.2, 81.4), ("win3", 43.8, 2.9, 81.9)]:
    means += [(f"CelebA {name}", pick(celeba, name), w, s), (f"CelebA {name} after DFR", pick(celeba, name, "dfr_worst"), d, None)]

print("\nmean and SD (test accuracy, %)")
for label, x, m, s in means:
    ok = check(label, x.mean(), m) & (s is None or check(label + " SD", x.std(), s))
    print(f"  {'ok ' if ok else 'BAD'} {label:42s} n={len(x):2d}  {x.mean():6.2f} +- {x.std():.2f}")

# Paired comparisons: (label, x, y, quoted mean, quoted low, quoted high)
R18, R50 = (lambda n: runs("window" if n == "win3" else "main", n)), (lambda n: runs("r50", n))
CEL = lambda n: pick(celeba, n)
cos = lambda n: at("cosine", "final", n)
cons = lambda n: at("constant", "selected", n)
coss = lambda n: at("cosine", "selected", n)
pairs = [
    ("late - early", R18("late"), R18("early"), 11.5, 8.8, 14.2), ("late - fixed", R18("late"), R18("fixed"), 4.0, 1.3, 6.8),
    ("win3 - ERM", R18("win3"), R18("erm"), 20.1, 17.1, 23.1), ("win3 - group DRO", R18("win3"), runs("baseline", "groupdro"), 9.1, 6.6, 11.6),
    ("late, budget 40% - 10%", runs("budget", "late", budget=.4), runs("budget", "late", budget=.1), 10.9, 8.4, 13.3),
    ("early, budget 40% - 10%", runs("budget", "early", budget=.4), runs("budget", "early", budget=.1), -1.1, -4.1, 1.9),
    ("cosine: late - early", cos("late"), cos("early"), 9.9, 7.5, 12.3), ("cosine: late - fixed", cos("late"), cos("fixed"), 6.8, 4.9, 8.7),
    ("cosine: win3 - late", cos("win3"), cos("late"), 9.5, 7.1, 11.8), ("cosine: fadeout - fadein", cos("fadeout"), cos("fadein"), 5.8, 4.0, 7.6),
    ("constant: fadein - fadeout", R18("fadein"), R18("fadeout"), 4.2, 2.0, 6.4),
    ("constant, selected: early - late", cons("early"), cons("late"), 0.2, -3.5, 3.9),
    ("cosine, selected: win3 - late", coss("win3"), coss("late"), 4.0, 1.9, 6.0),
    ("ResNet-50: late - early", R50("late"), R50("early"), 6.5, 0.8, 12.2), ("ResNet-50: late - fixed", R50("late"), R50("fixed"), 2.0, -1.3, 5.3),
    ("ResNet-50: win3 - ERM", R50("win3"), R50("erm"), 15.1, 10.9, 19.4), ("ResNet-50: win3 - late", R50("win3"), R50("late"), 8.9, 4.2, 13.6),
    ("last layer only - everything", runs("freezebody", "win3"), R18("win3"), 0.3, -1.9, 2.5),
    ("backbone only - everything", runs("freezehead", "win3"), R18("win3"), -2.2, -3.0, -1.4),
    ("blocks4 - fixed", runs("memory", "blocks4"), R18("fixed"), 2.7, -0.7, 6.1), ("blocks2 - fixed", runs("memory", "blocks2"), R18("fixed"), 1.3, -0.9, 3.6),
    ("CelebA: win3 - win0", CEL("win3"), CEL("win0"), 10.6, 6.7, 14.4), ("CelebA: win3 - ERM", CEL("win3"), CEL("erm"), 2.0, -2.4, 6.4),
    ("CelebA: late - early", CEL("late"), CEL("early"), 5.4, -2.9, 13.8),
]
print("\npaired differences in worst-group accuracy (points)")
for label, x, y, *quoted in pairs:
    m, lo, hi, wins, n = paired(x, y)
    ok = all([check(f"{label} {k}", v, q) for k, v, q in zip(("mean", "low", "high"), (m, lo, hi), quoted)])
    print(f"  {'ok ' if ok else 'BAD'} {label:34s} {m:6.2f} [{lo:6.2f}, {hi:6.2f}]  positive on {wins} of {n} seeds")

if errors:
    sys.exit("\nMismatch with the report:\n  " + "\n  ".join(errors))
print("\nAll quoted values match the saved results.")
