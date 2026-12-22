"""Quantify how much the original and fresh runs differ on the same conditions."""

import argparse
from pathlib import Path

import pandas as pd

keys = ["dataset", "arch", "p", "size", "method"]
parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path, nargs="?", default=Path("rerun"))
root = parser.parse_args().folder


def read(folder):
    return pd.read_csv(folder / "runs.csv").set_index(keys + ["seed"]).sort_index()


original = read(Path("results"))
fresh = read(root)
pd.testing.assert_index_equal(original.index, fresh.index)
assert len(fresh) == 96 and fresh.index.is_unique
table = pd.DataFrame({"original": original.conflict, "fresh": fresh.conflict})
table["change"] = table.fresh - table.original
summary = table.groupby(level=keys).mean()
summary.to_csv(root / "comparison.csv")
print(summary.round(2).to_string())
print("Mean absolute change across 32 condition means:", summary.change.abs().mean())
print("Largest absolute change:", summary.change.abs().max())
print("Identical conflict accuracies:", (table.change.abs() < 1e-8).sum())
