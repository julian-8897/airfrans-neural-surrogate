# Original-mesh viscous drag diagnostic

The study investigates the frozen epoch-390 Transolver's viscous-drag overprediction using 20 training and all 80 validation meshes. The official test and matched-geometry results motivate the study. Their meshes and per-case results are excluded from diagnostic development and ablation selection.

## Findings

**The viscous drag bias was already present on every sampled training shape. Restoring CFD velocities at the wall and in the first off-wall ring recovered reference viscous drag and wall shear exactly on all 100 meshes.** The wall clamp alone removed about 2% of the raw bias. Errors at rings 2 and beyond made zero difference to this force stencil.

| Quantity | Training (20) | Validation (80) |
| --- | ---: | ---: |
| Mean raw viscous drag bias | +0.07124 | +0.07010 |
| Mean no-slip viscous drag bias | +0.06973 | +0.06870 |
| Viscous overpredictions after clamping | 20/20 | 80/80 |
| Wall clamp's share of raw mean bias | 2.12% | 2.00% |
| Ring 1's share of mean bias after clamping | 100% | 100% |
| Mean total drag bias after restoring rings 0–1 | +0.00352 | +0.00478 |
| Mean CL bias after restoring rings 0–1 | +0.00307 | −0.00313 |

The validation-minus-training viscous bias was −0.00104, with a descriptive 95% interval of [−0.01266, +0.01041]. The observed bias therefore does not require an unseen shape. The experiment does not distinguish representation, training objective, execution on full meshes after training on sampled meshes, or other optimisation effects. The remaining total drag bias after ring 1 repair is entirely pressure drag. The repairs at rings 0–2 and 0–5 reproduced the same coefficients.

![Mean viscous drag bias before and after velocity replacement](original-drag-figures/drag-attribution.png)

Markers show case means and bars show the 10th–90th case percentiles.

### Boundary layer

The typical median ring-1 distance was about 2.10 × 10⁻⁶ chord. Validation tangential velocity was too high by 5.65 m/s in ring 1 and 5.17 m/s in ring 2. It was low by 2.78 m/s at distances 10⁻⁴–3 × 10⁻⁴ chord. In the reference y⁺ < 1 bin, mean signed u⁺ was 2.46 for the Transolver and 0.46 for CFD. The deepest rings still had velocity errors even though only the first ring directly affected integrated viscous drag.

| Ring-1 field | Training bias / RMSE | Validation bias / RMSE |
| --- | ---: | ---: |
| Tangential velocity (m/s) | +5.69 / 8.78 | +5.65 / 9.09 |
| Outward normal velocity (m/s) | +0.128 / 1.56 | +0.164 / 1.55 |
| Kinematic pressure (m²/s²) | +18.1 / 126 | −1.35 / 128 |
| Turbulent viscosity (m²/s) | −1.53 × 10⁻⁵ / 9.75 × 10⁻⁵ | −2.09 × 10⁻⁵ / 8.25 × 10⁻⁵ |

![Tangential velocity errors by wall distance and reference-scaled velocity profiles](original-drag-figures/boundary-layer-profiles.png)

The largest of the four leading/trailing-quarter validation means was +0.0464 in signed C_f on the trailing nominal-pressure side. The other quarter means were +0.00161 on the leading nominal-pressure side, +0.0237 on the leading nominal-suction side and +0.0187 on the trailing nominal-suction side. These quarter summaries weight the native wall vertices within each case. The figure uses twenty separate chordwise bins.

![Signed skin-friction error on both nominal sides](original-drag-figures/skin-friction.png)

Spearman ρ for viscous bias against Re, AoA and median ring-1 spacing was (−0.480, +0.224, −0.570) in training and (−0.601, +0.052, −0.558) in validation. These are marginal associations. The study does not vary operating conditions or spacing independently.

### Inputs and slice assignment

These are the medians across validation cases of their within-group median feature differences from the nearest wall node. The float32 distance channel resolved every one of the 81,190 validation ring-1 nodes from its paired wall node. The numerical gap was small on the input scale.

| Node group | Absolute normalised distance gap | RMS 64-distance gap (chord) | Normal-channel L2 gap |
| --- | ---: | ---: | ---: |
| Wall | 0 | 0 | 0 |
| Ring 1 | 4.44 × 10⁻⁶ | 1.23 × 10⁻⁶ | 16.44 |
| Ring 2 | 9.19 × 10⁻⁶ | 2.54 × 10⁻⁶ | 16.44 |
| Outer near-wall | 6.93 × 10⁻³ | 2.12 × 10⁻³ | 16.45 |
| Far field | 1.01 | 0.315 | 21.12 |

Across the ten validation meshes, mean ring-1/ring-2 slice cosine exceeded 0.99998 in every layer and mean Jensen–Shannon divergence was at most 1.01 × 10⁻⁵ nats. Ring 1 and the outer near-wall band also had cosine of at least 0.9958 in the first four layers. Their cosine fell to 0.813–0.911 in layers 6–8. Far-field and near-wall slice assignments were distinguishable in later layers. This supports testing distance encoding and first-ring supervision independently. It does not show that the individual nodes or their downstream messages were identical.

![Layer-wise slice-centroid overlap on the validation subset](original-drag-figures/slice-overlap.png)

## Verified run and reproduction

Job `951085` ran archive `f2bc0ef` and completed all 100 cases on one A100 80 GB PCIe. Slurm charged 505 A100-seconds and 1,010 CPU-core-seconds, or 0.1403 and 0.2806 hours respectively, within the 0.5 and 4 hour caps. The local verifier matched all case IDs and mesh digests to the pinned manifests, checked the checkpoint, freeze and training-only normaliser hashes, checked pressure preservation and recovery on every mesh, recomputed the layer/head slice overlaps and rebuilt the full summary. The maximum drift of the raw float32 centroid mass from one was 1.44 × 10⁻⁶. The verifier applies the same normalisation as the overlap calculation before checking probability mass.

The [registered run](../../experiments/2026-12-01-original-viscous-drag-diagnostic/runs/20261201T132635Z-cba4/run.json) links the commit, accounting and evidence digests. The diagnostic directory is `/parallel_scratch/jc02423/airfrans-original-20261120/checkout/outputs/2026-12-01-original-viscous-drag-diagnostic/20261201T132635Z-cba4/diagnostic`. Its sibling `verification/` directory retains the Slurm snapshot and verification evidence. The figure script verifies the saved summary before writing four vector PDFs, matching PNGs and a force table with each case and intervention. Two local builds produced byte-identical files.

```bash
uv run python scripts/verify_drag_diagnostic.py \
  "$diagnostic" "$train_stage" "$validation_stage" "$sacct_snapshot" 951085
uv run python scripts/plot_drag_diagnostic.py "$diagnostic" "$new_figures_dir"
```

The [Phase 2 decision draft](../decisions/2026-12-01-viscous-drag-phase-2.md) proposes two decoupled ablations with a fixed validation selection rule and budget. Approval is pending.

## Protocol

- **Cases.** Sort the pinned 720 training IDs by Reynolds number, angle and ID, then form five equal-count Reynolds strata. Within each stratum sort by angle, Reynolds number and ID, form four equal-count bands, and take each band's lower midpoint. Use the same rule with two angle bands to pick ten validation cases for slice inspection. The model makes one full-mesh forward per case. The command binds the checkpoint and normaliser to the approved freeze, compares both stage digests to the training record, confirms all 720 normaliser fit IDs and verifies each selected mesh pair before use.
- **Force counterfactuals.** Ring 1 contains every off-wall vertex of any native quad touching the wall, including the diagonal. Deeper rings are shared-cell hops. Use the AirfRANS adapter to score reference fields, raw predictions, a no-slip clamp, and successive ground-truth velocity replacements of rings 0–1, 0–2 and 0–5. Retain predicted pressure and turbulent viscosity in each intervention. Record total, pressure and viscous force coefficients in both axes and componentwise wall-shear RMSE. At a fixed mesh and inlet the viscous term is linear in velocity. Successive signed changes therefore attribute its no-slip bias to disjoint ring bands. Report the raw-to-clamp change separately. Require the first replacement to recover reference viscous drag and wall shear to numerical tolerance.
- **Boundary layer.** Report signed prediction-minus-reference errors and RMSE of chordwise tangential velocity, outward normal velocity, kinematic pressure and turbulent viscosity. Bin by topology, stored wall distance and estimated y⁺. The wall basis comes from the nearest native wall vertex, with tangents pointing towards increasing x. Use reference tangential shear for the friction velocity of both profiles. Limit y⁺ profiles to positive distances below 0.01 chord and report bin counts. Define first-cell spacing as median ring-1 wall distance. Correlate each case's no-slip viscous-drag bias with Re, AoA and spacing by Spearman rank.
- **Skin friction.** Project clamped and reference tractions onto the chordwise tangent, divide by half the square of inlet speed, and bin on twenty equal x/c intervals. Use the sign of the outward normal's y component to label the geometric upper and lower surfaces. The upper side is labelled nominal suction for non-negative reference lift, with the labels exchanged for negative lift. This convention locates signed errors along each side and in the leading and trailing quarters. Local pressure recovery and separation can change the physical interpretation.
- **Input and slice overlap.** Compare each selected node's actual float32 normalised distance, normal vector and RMS difference across all 64 positional distances to its nearest wall vertex. Inspect wall, rings 1 and 2, outer near-wall nodes beyond ring 2 with distance 0.001–0.01 chord, and far nodes with distance at least 0.1 chord. These are geometric regions. For each head and layer compute a mean soft assignment within each region and compare region centroids using cosine similarity and Jensen–Shannon divergence in nats. Hooks observe the production forward inputs and slice logits. The temperature and softmax match the frozen layer. Region means can hide local differences, and overlap alone cannot identify the cause of the velocity error.
- **Aggregation.** Average case metrics and bin means with equal case weights, omitting empty bins and retaining contributing counts. Divide the mean signed ring contribution by mean no-slip bias for split-level fractions. The descriptive validation-minus-training interval uses 10,000 independent case resamples per split with seed zero and does not quantify training-seed or split uncertainty.

## Execution

The approved study ceiling is 0.5 A100-hours and 4 CPU-core-hours in total, including failures and recovery. The first allocation reserves 15 minutes on one A100 and two CPUs, or 0.25 A100-hours and 0.5 CPU-core-hours. Reconcile actual allocation with Slurm before any retry. Use the verified frozen inputs from the original study and the matching training and validation stage directories. Register through `exp` and submit from the committed archive on Eureka2 parallel scratch with `AIRFOIL_SCRATCH`, `AIRFOIL_RUNTIME` and a new registered `EXP_OUT`.

```bash
sbatch --chdir="$archive" "$archive/configs/original-a100-drag-diagnostic.sbatch" \
  "$training_run" "$baselines" "$frozen" "$train_stage" "$validation_stage"
```

The inference directory contains `diagnostic.json` with the pinned inputs and case IDs, `cases.jsonl` with individual case metrics and mesh digests, `summary.json` with the study tables, and `metrics.json` with the flat tracker metrics.
