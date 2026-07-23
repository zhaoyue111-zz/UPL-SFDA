# Stage 2B Incremental Review

## Baseline Correction

The previous Stage 2A decision mixed two comparison scopes:

- same-epoch validation at `iter_000001`
- final expanded baseline metrics from existing UPL-SFDA

For one-epoch Stage 2A/2B sweeps, the direct baseline is:
`results_TMI/tensity_transform_qkv_P0_liver/validation/iter_000001/metrics_summary.csv`

That original summary only had Dice/IoU/mIoU, so extended same-epoch metrics were recomputed from the saved predictions:
`results_TMI/tensity_transform_qkv_P0_liver/metrics_expanded_iter000001_summary.csv`

## Same-Epoch Baseline

| metric | existing UPL iter 1 |
| --- | ---: |
| Dice | 0.671880 |
| mIoU | 0.519127 |
| Precision | 0.778711 |
| Recall | 0.611559 |
| FP volume | 150223.50 |
| Connected components | 44.00 |
| Pred/GT ratio | 0.784390 |

## Stage 2A Best

Best Stage 2A setting was `w_min=0.5`.

| metric | Stage 2A w_min=0.5 |
| --- | ---: |
| Dice | 0.686956 |
| mIoU | 0.535493 |
| Precision | 0.757144 |
| Recall | 0.649495 |
| FP volume | 180503.25 |
| Connected components | 36.88 |
| Pred/GT ratio | 0.857569 |

## Stage 2B Results

Both runs used `w_min=0.5`, original global entropy, soft shell teacher labels, and background restricted outside a dilated foreground envelope.

| setting | Dice | mIoU | Precision | Recall | FP volume | Components | Pred/GT ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dilation=3 | 0.687816 | 0.536382 | 0.751421 | 0.655137 | 188233.38 | 42.75 | 0.871616 |
| dilation=5 | 0.688969 | 0.537585 | 0.749414 | 0.658968 | 191943.75 | 47.00 | 0.879740 |

## Decision

Stage 2B improves Dice, mIoU, and Recall over both same-epoch existing UPL and Stage 2A.

The best Stage 2B setting is dilation radius 5. It has the highest Dice and Recall among the Stage 2B runs. The tradeoff is lower precision and higher FP volume than Stage 2A, but FP volume is still far below the final existing UPL expanded baseline.

The final absolute gate is not yet met:

- Dice target: 0.696928; current best: 0.688969
- Recall target: 0.865; current best: 0.658968

Proceed to Stage 2C from dilation radius 5 if continuing the planned incremental sequence.
