# Stage 2 Incremental Review

Plan source: `UPL_SFDA_incremental_plan.md`

## Code checks

- `conda run -n voxtell python -m py_compile run_3d_upl_CUDA.py` passed.
- Stage 2 regional pseudo-label helper smoke check passed.
- Stage 2 was launched with `config/train3d_stage2_core_shell_bg.cfg` in the `voxtell` environment.

## Stage 2 setting

- Restored original global entropy supervision with `entropy_mode = global`.
- Added regional pseudo supervision:
  - `core_fg`: hard foreground supervision.
  - `reliable_bg`: hard background supervision.
  - `boundary_shell`: excluded from hard pseudo label and supervised with consistency.
- Disabled decoder-wise validation metrics for the Stage 2 run to avoid the extra validation pass.

## Epoch 1 validation

Result directory:
`results_TMI/stage2_core_shell_bg_lora_qkv_single_gpu_P0_liver/validation/iter_000001`

Compared against expanded existing UPL-SFDA baseline:
`results_TMI/tensity_transform_qkv_P0_liver/metrics_expanded_existing_upl_summary.csv`

| metric | existing UPL-SFDA | Stage 2 epoch 1 |
| --- | ---: | ---: |
| mean_dice | 0.696928 | 0.688908 |
| mean_precision | 0.580089 | 0.750343 |
| mean_recall | 0.875638 | 0.658098 |
| mean_fp_volume | 642928.75 | 190632.25 |
| mean_fn_volume | 135441.38 | 373355.50 |
| mean_hd95 | 157.073 | 100.661 |
| mean_assd | 28.441 | 15.762 |
| mean_connected_components | 64.50 | 45.38 |
| mean_pred_gt_volume_ratio | 1.517096 | 0.877365 |

## Decision

Stage 2 is invalid under the plan criteria.

Although false-positive volume, predicted/GT volume ratio, precision, HD95, ASSD, and connected components improved, the recall dropped by about 21.75 percentage points and Dice dropped below the existing UPL-SFDA baseline. This violates the plan requirement that Dice should not fall below existing UPL and recall drop should be within 1 point.

Training was stopped after epoch 1 validation. Do not enter Stage 3 from this run.
