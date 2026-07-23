# Stage 2A Incremental Review

Plan source: user Stage 2A/2B/2C instructions on 2026-07-22.

## Implementation

- Restored global entropy with `entropy_mode = global`.
- Restored original UPL foreground/background hard supervision.
- Added `stage2a_soft_shell` pseudo-region mode:
  - foreground confidence: original UPL reliable foreground.
  - background confidence: original UPL reliable background.
  - boundary shell: voxels between `background_threshold` and `pseudo_threshold`.
  - boundary shell supervision: soft teacher target from the first forward mean probability.
  - shell weight: `w_min + (1 - w_min) * reliability`.
- Added `run_final_test = False` so sweep runs stop after validation metrics.
- Code compile check passed with `conda run -n voxtell python -m py_compile run_3d_upl_CUDA.py`.

## Baselines

Existing UPL-SFDA final expanded validation baseline:
`results_TMI/tensity_transform_qkv_P0_liver/metrics_expanded_existing_upl_summary.csv`

| metric | baseline |
| --- | ---: |
| Dice | 0.696928 |
| Precision | 0.580089 |
| Recall | 0.875638 |
| FP volume | 642928.75 |
| Connected components | 64.50 |
| Pred/GT volume ratio | 1.517096 |

Same-epoch existing UPL validation baseline:
`results_TMI/tensity_transform_qkv_P0_liver/metrics_expanded_iter000001_summary.csv`

| metric | baseline iter 1 |
| --- | ---: |
| Dice | 0.671880 |
| mIoU | 0.519127 |
| Precision | 0.778711 |
| Recall | 0.611559 |
| FP volume | 150223.50 |
| Connected components | 44.00 |
| Pred/GT volume ratio | 0.784390 |

## Stage 2A Results

All runs used one training epoch and validation on 8 cases.

| setting | Dice | Precision | Recall | FP volume | Connected components | Pred/GT ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w_min=0.3` | 0.686844 | 0.759847 | 0.647671 | 177456.63 | 36.38 | 0.852520 |
| `w_min=0.5` | 0.686956 | 0.757144 | 0.649495 | 180503.25 | 36.88 | 0.857569 |
| `w_min=0.7` | 0.686891 | 0.759854 | 0.647755 | 177481.25 | 35.88 | 0.852643 |

## Decision

Stage 2A is positive under same-epoch comparison, but still below the final absolute gate.

Compared with existing UPL at `iter_000001`, all three `w_min` values improve Dice, mIoU, and Recall. The best Stage 2A setting is `w_min=0.5`, with the highest Dice and Recall among the three settings.

Compared with the final expanded baseline gate, all three settings are still below `Dice >= 0.696928` and `Recall >= 0.865`. That final gate should be used for deciding whether to enter later stages after the full 2A/2B/2C sequence, not for judging whether Stage 2A improved over same-epoch existing UPL.

Proceed to Stage 2B from `w_min=0.5`.
