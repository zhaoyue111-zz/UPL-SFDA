# Stage 1 Summary

Baseline: existing UPL-SFDA final predictions from `results_TMI/tensity_transform_qkv_P0_liver/adapted_voxtell_pred`.

Expanded baseline summary:

- Dice: 0.696928
- mIoU: 0.536912
- Precision: 0.580089
- Recall: 0.875638
- FP volume: 642928.75
- FN volume: 135441.375
- HD95: 157.072722
- ASSD: 28.440758
- Connected components: 64.5
- Largest component ratio: 0.930003
- Prediction / GT volume: 1.517096

Stage 1 experiments:

- `entropy_off`: stopped after epoch 1 validation. It reduced FP volume versus existing UPL-SFDA but Dice and Recall dropped substantially. Not effective.
- `entropy_confident`: stopped after epoch 1 validation. Dice 0.687208, mIoU 0.535782, Precision 0.759162, Recall 0.648901, FP volume 178642.875, HD95 97.570835, connected components 37.375, prediction / GT volume 0.855133. Not effective because Dice dropped and Recall dropped by more than 1 percentage point.
- `entropy_exclude_boundary`: stopped after epoch 1 validation. Dice 0.687196, mIoU 0.535764, Precision 0.758860, Recall 0.649086, FP volume 178996.0, HD95 97.734565, connected components 38.0, prediction / GT volume 0.855702. Not effective because Dice dropped and Recall dropped by more than 1 percentage point.

Decision: Stage 1 did not meet the entry condition for Stage 2. Do not continue to Stage 2 without revising the Stage 1 settings or pseudo-label policy.
