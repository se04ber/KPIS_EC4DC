# Layer study 1 (lr 1e-3, rank 16, 4 seeds, dev accuracy %)

**4 seeds (0, 1, 2, 3), 120 runs, lr 1e-3, rank 16.** All numbers below are means over the 4 seeds.

Default config (from the grid search, `../draft_gridsearch_1.md`), only the layers with LoRA change:

| setting | value |
|---|---|
| model | bert-base-uncased, frozen, + new classifier |
| LoRA | rank 16, alpha 32, dropout 0.1, on query + value |
| learning rate | 1e-3 |
| epochs | 2 (SST-2, AG News), 4 (20 NG) |
| batch, max tokens | 32, 128 |
| weight decay, warmup | 0.01, 6% |
| data | train 20000 (20 NG: all), dev 2000 (SST-2: half of validation, 436) |
| runs | 10 layer sets x 4 seeds x 3 datasets = 120, Kaggle T4 |

Notebook: `Experiment/Draft_addLayerStudy.ipynb`.

| LoRA in layers | SST-2 | AG News | 20 NG |
|---|---|---|---|
| none (classifier only) | 77.8 | 79.6 | 37.7 |
| 12 | 90.9 | 91.9 | 66.0 |
| 9-12 (top 4) | 90.0 | 92.7 | 69.9 |
| 8-12 | 90.6 | 93.0 | 70.2 |
| 1-12 (all) | 91.2 | 93.6 | 72.3 |
| 1-4 (bottom 4) | 87.8 | 91.8 | 64.0 |
| 1 (bottom only) | 84.1 | 90.1 | 54.4 |

Seed SD: about 0.5 to 1 points, layer 1 on 20 NG 3.5. Sets 10-12, 4-12 and 2-12 are in `layer_summary.csv` and the plot.

- H1, last layer vs none: +12 to +28 points. Biggest jump by far. Holds.
- H2, all 12 vs last 5: +0.6 (SST-2, noise), +0.7 (AG News), +2.1 (20 NG). Small, grows with harder data.
- H3, top 4 vs bottom 4: +2.2, +0.9, +6.0. Top layers win on all three. Holds.
- Short sentences (SST-2): last layer is enough. Longer texts with more classes (20 NG): more layers keep helping.
- Matches the grid search within about 0.5 points.
- "none" was trained at lr 1e-3 only, so it is a weak baseline. It shows what LoRA adds in our setup, not the best frozen result.
- Dev scores only, test untouched.

Plots:
- `layer_study.png` / `.svg`: accuracy against number of LoRA layers per dataset, ± 1 SD. Blue line from the top down (0 = none), red squares lower layers only. Shows H1 to H3 at a glance.
- `../grid_main_effects.png`: grid search, accuracy against lr, rank and layers. lr matters most.
- `../grid_heatmaps.png`: full grid, mean accuracy per setting. Where the defaults come from.
- `../grid_variance_heatmaps.png`: seed SD per grid setting. Low lr and rank 1 are unstable.

Data: `layer_results.csv` (per run), `layer_summary.csv` (mean, SD, trainable weights per set).
