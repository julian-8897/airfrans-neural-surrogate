# Original-mesh drag ablation campaign

The [accepted decision](../decisions/2026-12-01-viscous-drag-phase-2.md) fixes the interventions, seed, original 720/80 stages, 398-epoch schedule and validation thresholds. [The experiment record](../../experiments/2026-12-04-original-viscous-drag-ablations/experiment.json) tracks qualification, both arms and the gated evaluations.

## Execution and artefacts

1. Run the qualification batch file on one A100. It fits the distance encoding from the complete training stage, compares the three update paths on the same training probes after warm-up and writes the projections and fitted normaliser. The launcher checks the fit against 16 hours for each arm. Its projection takes the larger of the previous allocation scaled by the measured update-time ratio and the projected update cost plus a 600-second allowance.
2. Submit each arm with at most 16 hours, after reconciling all recorded jobs and reservations. The training outputs include the full epoch log, ordinary best checkpoint and separate fixed epoch-390 export. Recovery retains the fixed-epoch weights in the atomic resume state.
3. The validation evaluation depends on both successful training jobs. It reproduces the frozen baseline on all 80 validation meshes and seals the selection against the saved, unrounded Phase 1 values. A no-qualifier decision exits with code 4 after writing and verifying the result.
4. Slurm releases the held-out job only after a successful qualifying validation exit. Before accessing either cohort, the evaluator recomputes selection from the validation case log and verifies the winning checkpoint and normaliser digests. It retains exactly one full-mesh prediction per case. A separate verification pass reloads the meshes and predictions, verifies hashes and rescoring, and rebuilds the comparisons with the original frozen results. A negative gate cancels the dependent job before allocation. The held-out job contains no solver calls.
5. Reconcile terminal Slurm states and actual allocation in `exp`. Retain case records, verification evidence and figures in new output directories. The report builder can regenerate the validation table and plot. After a qualifying run it includes both held-out comparisons.

An explicit local controller advances those steps from a registered qualifier receipt and a committed archive. It only books the training allocations once qualification has finished within the measured limits. It keeps a local receipt ledger and reserves all remaining stages before each submission. It uses create-only scratch paths and reconciles the original receipt after an interrupted submission.

```bash
uv run python scripts/run_drag_ablation_campaign.py \
  "$archive_revision" "$qualification_run" "$qualification_job" "$local_control"
```

The controller writes terminal accounting and a generated report under the local control directory. If an allocation stops before producing its required evidence, review its Slurm exit and budget before making another reservation. A held-out result is reportable only with the independent verification evidence.

## Verified results (2026-12-05)

All five allocations completed within the approved 33.5 A100-hour and 4 CPU-core-hour caps with zero new OpenFOAM runs. Qualification (`961084`, [20261204T102313Z-6a74](../../experiments/2026-12-04-original-viscous-drag-ablations/runs/20261204T102313Z-6a74/run.json)) fitted `sdf_d0 = 2.10119 × 10⁻⁶` on the 720 training meshes and measured 1.09% step-time overhead for the tangential loss arm. Both arms then completed all 398 epochs from `checkout-1c35efc` and exported fixed epoch-390 weights.

| Stage | Slurm job | Experiment run | A100-seconds | Outcome |
| --- | --- | --- | ---: | --- |
| Qualification | `961084` | [20261204T102313Z-6a74](../../experiments/2026-12-04-original-viscous-drag-ablations/runs/20261204T102313Z-6a74/run.json) | 306 | Fitted `asinh` normaliser; projected arms within 16 h |
| Distance encoding | `961265` | [20261204T113500Z-b4d3](../../experiments/2026-12-04-original-viscous-drag-ablations/runs/20261204T113500Z-b4d3/run.json) | 51,470 | 398 epochs; epoch-390 checkpoint exported |
| Tangential loss | `961266` | [20261204T113504Z-a35b](../../experiments/2026-12-04-original-viscous-drag-ablations/runs/20261204T113504Z-a35b/run.json) | 52,040 | 398 epochs; epoch-390 checkpoint exported |
| Validation gate | `961267` | [20261204T113509Z-127b](../../experiments/2026-12-04-original-viscous-drag-ablations/runs/20261204T113509Z-127b/run.json) | 349 | Selected `distance` on 80 validation meshes |
| Gated held-out + verification | `961268` | [20261204T113513Z-0368](../../experiments/2026-12-04-original-viscous-drag-ablations/runs/20261204T113513Z-0368/run.json) | 991 | Verified 260 held-out predictions and summaries |

Phase 2 used 104,165 A100-seconds (28.93 A100-hours vs 33 cap). Phase 3 used 991 A100-seconds (0.28 A100-hours vs 0.5 cap) and 1,982 CPU-core-seconds (0.55 CPU-core-hours vs 4 cap).

### Validation selection (80 cases, epoch 390)

| Metric | Frozen baseline | Distance encoding | Tangential loss | Qualification threshold |
| --- | ---: | ---: | ---: | ---: |
| Viscous drag MAE | 0.06870 | 0.004904 | 0.0008707 | ≤ 0.05496 |
| Wall-shear RMSE (m²/s²) | 47.42 | 9.713 | 7.592 | < 47.42 |
| Lift MAE | 0.02754 | 0.01882 | 0.03554 | ≤ 0.03030 |
| Off-wall velocity MSE (m²/s²) | 7.324 | 2.828 | 2.457 | ≤ 8.057 |

Distance encoding passed every threshold and won selection (checkpoint SHA-256 `c8734228ffdbdd54088db9a0d7222e2f3595563497a2950854b4250e721576f7`, normaliser SHA-256 `d6dd700eb239e4b50c63ac7823243c60fe079c6b4a0a09c3a072e2140b594168`). Tangential loss achieved lower viscous drag and wall-shear error but failed the lift MAE gate.

![Validation metrics and qualification thresholds](drag-ablation-figures/validation.png)

### Gated held-out evaluation (260 verified cases)

Independent verification confirmed the freeze (`1e3c4e9c31de86d54c73ab05e2bbe8cdcac63fcfac6f84b9b149ff8e55f3d5ba`), all 260 prediction digests and the rebuilt summary (`c8fbc5037ae01456a1b18f43317b56162f16f6c37581672e56ed0065abd6f6bc`).

| Cohort | Metric | Frozen baseline | Distance encoding | Paired Δ [95% CI] |
| --- | --- | ---: | ---: | --- |
| Official test (200) | Total drag MAE | 0.07531 | 0.00520 | −0.07012 [−0.07357, −0.06681] |
| Official test (200) | Viscous drag MAE (mean bias) | 0.07025 (+0.07025) | 0.00558 (−0.00543) | −0.06466 [−0.06830, −0.06122] |
| Official test (200) | Wall-shear RMSE (m²/s²) | 48.61 | 10.32 | |
| Official test (200) | Lift MAE | 0.02468 | 0.02480 | +0.00011 [−0.00473, +0.00569] |
| Official test (200) | Drag / lift Spearman ρ | 0.5343 / 0.9985 | 0.7256 / 0.9988 | |
| Matched NACA (30) | Total drag MAE | 0.06180 | 0.00687 | −0.05494 [−0.06018, −0.05060] |
| Matched NACA (30) | Viscous drag MAE (mean bias) | 0.05537 (+0.05537) | 0.00684 (−0.00684) | −0.04853 [−0.05384, −0.04422] |
| Matched NACA (30) | Wall-shear RMSE (m²/s²) | 36.34 | 9.00 | |
| Matched NACA (30) | Lift MAE | 0.01986 | 0.01786 | −0.00199 [−0.00635, +0.00258] |
| Matched NACA (30) | Drag / lift Spearman ρ | 0.0905 / 0.9867 | −0.0558 / 0.9640 | |
| Matched UIUC (30) | Total drag MAE | 0.09880 | 0.01069 | −0.08811 [−0.09603, −0.08044] |
| Matched UIUC (30) | Viscous drag MAE (mean bias) | 0.09528 (+0.09528) | 0.00692 (−0.00692) | −0.08835 [−0.09577, −0.08120] |
| Matched UIUC (30) | Wall-shear RMSE (m²/s²) | 111.48 | 12.05 | |
| Matched UIUC (30) | Lift MAE | 0.05576 | 0.05953 | +0.00377 [−0.00473, +0.01299] |
| Matched UIUC (30) | Drag / lift Spearman ρ | 0.0505 / 0.8768 | −0.0674 / 0.8883 | |

![Held-out force errors before and after the ablation](drag-ablation-figures/heldout.png)

Distance encoding eliminated the large positive viscous-drag bias across all three cohorts and raised official-test drag Spearman ρ from 0.5343 to 0.7256 while preserving lift accuracy. At the fixed matched operating point (`Re = 4 × 10⁶`, `AoA = +4°`), a small negative viscous-drag bias (−0.0068 to −0.0069) remains and shape-to-shape drag ranking stays near zero on both NACA and UIUC cohorts.
