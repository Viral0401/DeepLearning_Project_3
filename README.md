# When should a network see the counterexamples?

**Timing and shortcut learning at a fixed exposure budget**
NYU Tandon, CS-GY 6953 Deep Learning, Fall 2026, Project 3
Viral Dalal, Shashwat Nimesh Shah, Aditya Patil

[Report (PDF)](report/report.pdf) · [Waterbirds notebook](notebooks/Waterbirds_Timing.ipynb) · [CelebA notebook](notebooks/CelebA_Timing.ipynb) · [Pilot study](pilot_mnist)

Networks learn shortcuts, such as recognizing a waterbird by the water behind it. Showing the few training images that contradict the shortcut more often is a common fix. We ask **when** they should be shown. Every schedule below shows exactly the same number of counterexamples. Only the timing changes.

![Budget and window experiments](figures/waterbirds/ablations.png)

## Main results

Worst-group test accuracy (%), mean ± SD.

| Method | Waterbirds, ResNet-18 (10 seeds) | Waterbirds, ResNet-50 (5 seeds) | CelebA subset, ResNet-18 (5 seeds) |
|---|---|---|---|
| Standard training (ERM) | 54.0 ± 3.2 | 68.2 ± 1.7 | 41.8 ± 3.1 |
| Counterexamples in the first quarter (`win0`) | 45.9 ± 2.6 | not run | 33.2 ± 3.2 |
| Evenly spread (`fixed`) | 58.2 ± 2.8 | 72.4 ± 2.0 | 37.7 ± 3.7 |
| Second half (`late`) | 62.3 ± 2.4 | 74.4 ± 1.9 | 42.0 ± 5.2 |
| **Last quarter (`win3`)** | **74.1 ± 1.9** | **83.3 ± 1.9** | **43.8 ± 2.9** |
| DFR on ERM features (reproduction, uses validation group labels) | 87.2 ± 0.4 | 90.4 ± 0.4 | 83.4 ± 2.5 |

* **Timing matters.** The last quarter beats the first quarter on both datasets.
* **It has limits.** On CelebA, no schedule clearly beats standard training. Cosine learning-rate decay reverses the order of the two fading schedules. Selecting the best validation epoch removes the gap between `early` and `late`.
* **Where it happens.** Updating only the last layer or only the backbone in the final window recovers nearly all of the gain. Only the backbone does so without losing average accuracy.
* **Not settled.** Our test of a memorization explanation points in the predicted direction, but its interval includes zero.

## Check the numbers in one minute (no GPU, no data)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python check_report.py
```

The script recalculates the main tables and paired comparisons of the report from the saved per-run results. It fails if a checked value does not match.

## Rerun the experiments

Open a notebook in [Google Colab](https://colab.research.google.com), choose a GPU runtime and select **Run all**. All dependencies are preinstalled on Colab. We used torch 2.14.1 and torchvision 0.29.1 on an A100.

| Notebook | Runs | Training time on an A100 | Download |
|---|---|---|---|
| `Waterbirds_Timing.ipynb` | 410 | about 3 hours | 0.5 GB, automatic |
| `CelebA_Timing.ipynb` | 30 | about 40 minutes | 3.8 GB, automatic |

* Each run is saved to Google Drive and skipped if it already exists, so a disconnected session continues where it stopped.
* For a quick test, set `SMOKE = True` in the first code cell. It uses a tiny subset, one seed and four epochs.
* For fewer runs, shorten `seeds` in the `CFG` cell.
* Seeds fix the initialization, sampling and augmentation. Different GPUs or library versions can still change results slightly.

## Repository

| Path | Contents |
|---|---|
| `notebooks/` | Both notebooks with their full outputs: data, schedules, training, DFR, group DRO, statistics, figures and Grad-CAM |
| `results/` | One row per run: accuracy per group, DFR results, and final and selected epochs |
| `check_report.py` | Recalculates the report's numbers from `results/` |
| `figures/` | Figures produced by the notebooks |
| `report/` | LaTeX source and PDF |
| `pilot_mnist/` | Our earlier study of colored patches on MNIST and Fashion-MNIST, with its own README, tests and results. Originally published at [Shashwatshah02/Deep-Learning-Project-3](https://github.com/Shashwatshah02/Deep-Learning-Project-3) |

### Files in `results/`

| File | Rows | Columns |
|---|---|---|
| `waterbirds_runs.csv` | 410 | experiment, schedule, seed, budget, worst-group and average test accuracy, accuracy per group (`g0` to `g3`), validation worst group, minutes |
| `waterbirds_checkpoints.csv` | 260 | accuracy at the final epoch and at the epoch selected on validation data |
| `waterbirds_dfr_resnet18.csv`, `waterbirds_dfr_resnet50.csv` | 60, 35 | accuracy before and after refitting the last layer |
| `celeba_runs.csv` | 30 | same as above, with DFR included |

Groups are numbered `2 * label + attribute`. On Waterbirds, `g1` (landbird on water) and `g2` (waterbird on land) are the counterexamples. On CelebA it is `g3` (blond men). The `constant` runs and 25 of the `memory` runs repeat earlier seeds to log more detail. They are not independent evidence.

## Sources and acknowledgments

* Data: [Waterbirds](https://github.com/kohpangwei/group_DRO) (Sagawa et al., 2020) from the [WILDS](https://wilds.stanford.edu) copy, and [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (Liu et al., 2015) from the [flwrlabs/celeba](https://huggingface.co/datasets/flwrlabs/celeba) mirror. CelebA is for non-commercial research use.
* Methods reproduced from their papers: [DFR](https://arxiv.org/abs/2204.02937) (Kirichenko et al., 2023) and [group DRO](https://arxiv.org/abs/1911.08731) (Sagawa et al., 2020).
* AI use: Claude (Anthropic) helped design the experiments, write the notebooks and analysis code, and draft the report. The pilot study used OpenAI ChatGPT/Codex. We ran all experiments and are responsible for the content.
