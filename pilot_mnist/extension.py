"""Fresh paired MNIST CNN trials. Keep results separate from the original study."""

import sys

import run

if __name__ == "__main__":
    data = run.load("mnist")
    for seed in map(int, sys.argv[1:]):
        for policy in ("fade", "reverse", "early", "late"):
            run.run("mnist", data, seed, policy)
