> This is the pilot study of the project. The main study is described in the [top-level README](../README.md).

# When does a color patch become a shortcut?

**NYU Tandon · CS-GY 6953 Deep Learning · Fall 2026 · Project 3**

[Read the seven-page report](ShortcutLearning.pdf) · [Inspect the executed notebook](Review.ipynb) · [Compare the CPU runs](rerun/comparison.csv) · [Review paired trials](extra/paired.csv)

Does a classifier rely more on a color cue if it sees the cue early in training? We held total exposure fixed at 28,000 patches over 56,000 image presentations. On MNIST, the original CNN averaged 79.20% accuracy under conflicting colors with gradual introduction and 56.66% with gradual removal. Fashion-MNIST and the MLP did not show the same advantage.

**Additional MNIST trials.** All ten fresh seeds favored later exposure. The mean paired gain was 32.33 percentage points (95% interval 25.81 to 38.85). With identical final-epoch masks, the gain was 31.31 points (25.15 to 37.47). These estimates describe training variation on one fixed split.

![Conflict accuracy by hue distance for the original and additional MNIST seeds](extra/hue.png)

The validation rule changes color by one step. Larger distances reveal an accuracy gap that this validation rule largely misses. The analysis groups the existing wrong-color tests by hue distance. Each digit receives one wrong color.

## Inspect the evidence

| Folder | Contents |
|---|---|
| [results](results) | Original AMD EPYC study, 32 conditions × 3 seeds |
| [rerun](rerun) | Same 96 fits repeated on Apple silicon, including a comparison of all 32 means |
| [extra](extra) | Four MNIST CNN schedules × 10 new seeds, paired results and hue analysis |

Each fit includes an epoch log and a compressed archive of 10,000 test predictions per condition. The rerun reuses seeds 11, 22 and 33. Keep those fits separate when estimating uncertainty. The ten new seeds are 44 through 143 in steps of 11. Each paired difference subtracts the earlier-exposure accuracy from the later-exposure accuracy. The 95% intervals use the sample standard error across ten seeds and a Student t critical value of 2.262.

## Set up

Run from the repository root with Python 3.12. Both CPU runs used PyTorch 2.15.0 with one PyTorch thread per training process. On Linux, the optional CPU wheel avoids GPU dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Linux CPU only
# python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### Check saved results without downloading datasets

```bash
python -m unittest -v
python audit.py
python audit.py rerun
python compare.py rerun
python paired.py extra
python hue.py extra
python report.py
```

The two audits recompute seven prediction metrics, verify the exact exposure schedules and compare grouped means and standard deviations. The paired analysis verifies all four accuracy measures in each additional fit. The final commands regenerate the comparison tables, hue plot and manuscript. The paper contains interpretation specific to these archived runs. Review its prose before reporting other runs. To execute the notebook locally, install Jupyter and open Review.ipynb in this environment.

### Retrain everything

```bash
bash reproduce.sh
```

This checks package versions, runs the tests, downloads and verifies the datasets, trains 96 original configurations and 40 new fits, then generates the comparisons in `replication/` and `replication/extra/`. Existing JSON records are skipped for resuming. Use `OUT=another_run bash reproduce.sh` for a fresh run. Do not combine partial runs from different environments. Training time depends on hardware. Use the JSON seconds field for measured training and evaluation time per fit.

Compare `replication/comparison.csv` and `replication/extra/paired.csv` with the archived results. For an optional strict test against the original CPU predictions, run `python verify.py replication`. This checks every array including floating-point confidence. It is expected to fail across the two CPU platforms used here. GPU execution was not tested.

## Experiment map

- run.py loads [MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), creates the patch interventions and trains the CNN and MLP. residual.py runs the additional two-block residual CNN. No pretrained weights. All convolutions use stride 1 and padding 1. No dropout or batch normalization. Adam defaults except lr 0.002. Seven epochs, batch 200, cross-entropy. The split uses NumPy seed 2026, 8000 train, 1000 validation and 10000 official test images per dataset.
- Each seed (11, 22, 33) runs 7 CNN schedules per dataset, 5 extra MNIST agreement values, 3 extra MNIST sizes, 5 MLP and 5 residual runs. 32 conditions × 3 seeds. Training uses the same seed-dependent permutations within each paired schedule comparison. At p=100 a cue is always correct when visible. Only agreement sweeps include wrong colors during training.
- JSON names encode dataset, seed, policy, percent agreement, side length and model. always and clean mean always visible and never visible. fixed means half visible. fade means decreasing visibility, reverse increasing. early and late are the exploratory final-epoch controls added after the main results. Epoch curve columns are visible count, average batch loss, absent validation accuracy and cyclic conflict validation accuracy. JSON seconds cover training and evaluation.
- NPZ files contain true labels y, wrong cue IDs wrong, predicted classes for aligned/absent/random/conflict and confidence for conflict. Accuracy, follow (predict the assigned wrong cue), flip (prediction changed relative to absent) and lost (correct absent then followed wrong cue) use all 10000 test images as denominator, in percent. summary.csv has two header rows for mean and sample SD. Plots use archived data. report.py contains the interpretation of the original run and should be revisited if experiments change.
- Use verify.py to compare the predictions and confidence values after a fresh CPU run. The offline audit checks saved outputs only.

## Attribution

OpenAI ChatGPT/Codex assisted with study design, code, running experiments, analysis and writing. Team metadata is stored in team.json. The report embeds Latin Modern fonts from [CTAN](https://ctan.org/pkg/lm) under the included GUST Font License. The original datasets remain with their respective providers. See the report for the papers that motivated this study.
