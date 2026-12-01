# Original-mesh viscous drag diagnostic

The proposed development run asks how much of the frozen epoch-390 Transolver's viscous drag error enters through the wall and its adjacent vertices. Use all 80 validation cases and 20 training cases, chosen at the midpoints of equal-width strata in the pinned training order. The command verifies the frozen inputs, both stage manifests against the training record and the hashes of each mesh it opens. The existing official test and matched-transfer results motivate the study. Keep both held-out cohorts out of diagnostic development and ablation selection.

## Reading the outputs

- `diagnostic.json` records the checkpoint, normaliser, stage hashes and case IDs. `cases.jsonl` records the mesh hashes and diagnostics for each case. `metrics.json` contains the split-level signed mean bias, clamp effect, overprediction count and band contributions.
- A ring is a hop through a shared volume cell. Ring 1 includes every off-wall vertex in a cell touching the wall, including diagonal vertices of a quad. Bands cover the wall, ring 1, ring 2, rings 3–5 and the remaining mesh.
- Viscous drag is linear in velocity for a fixed mesh and inlet. Each signed contribution uses the production AirfRANS force adapter on the no-slip prediction minus the reference velocity, with the residual set to zero outside that band. A positive contribution is the amount the integrated coefficient would fall if those velocities were restored to reference. The sum must recover the no-slip bias within floating-point tolerance. The raw-to-clamped change is recorded separately. Pressure and turbulent viscosity do not enter the viscous term.
- The ring summaries report raw signed errors and RMSE in the nearest wall vertex's outward-normal and chordwise tangential directions, in m/s. They also report physical wall-distance quantiles, the difference from that wall vertex in the model's float32-normalised distance channel and how often that gap rounds to zero. The distance channel alone cannot establish what features the learned model uses.
- The profiles use the stored wall distance and the tangential reference traction at the nearest wall vertex. Both curves use the same reference friction velocity, so their difference reflects a velocity error. These point-weighted profiles cover the first five rings and are approximate near high curvature and separation. Each bin includes its count, and nodes with zero reference friction velocity or non-positive wall distance are counted separately.

A similar bias on train and validation would show that the error already occurs on seen shapes. A dominant ring-1 contribution would locate the error in the force calculation. Neither result identifies a training cause. Use the velocity and input summaries to prioritise a separate validation experiment that changes one mechanism at a time.

## Proposed first run

One Eureka2 allocation capped at 15 minutes on one A100 and two CPUs, at most 0.25 A100-hours and 0.5 CPU-core-hours, with no solver or training. This is a wall-time reservation. The full-checkpoint diagnostic runtime has yet to be measured.

After protocol and budget approval, register the run with `exp` and submit from the archived checkout on parallel scratch. Use the retained training output, baselines and freeze linked by the [official evaluation record](../../experiments/2026-11-20-original-mesh-transfer/runs/20261121T000903Z-5494/run.json) and the original training and validation stages. The batch entry point expects `AIRFOIL_SCRATCH`, `AIRFOIL_RUNTIME` and the registered `EXP_OUT`.

```bash
sbatch --chdir="$archive" "$archive/configs/original-a100-drag-diagnostic.sbatch" \
  "$training_run" "$baselines" "$frozen" "$train_stage" "$validation_stage"
```
