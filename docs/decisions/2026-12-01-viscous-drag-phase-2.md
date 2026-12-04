# Phase 2 viscous-drag ablations

- Date approved: 2026-12-04
- Status: **accepted** (Option A: 2 decoupled arms + automatic single-shot Phase 3 held-out evaluation if an arm qualifies)
- Scope: validation comparison of two decoupled arms on the original-mesh full task, followed automatically by one frozen held-out evaluation on the 200 official test cases and 60 sealed matched UIUC/NACA cases if at least one arm qualifies on validation

## Rationale

The frozen checkpoint overpredicted mean viscous drag by +0.06973 in training and +0.06870 in validation. Restoring the wall and ring 1 removed all viscous bias on every case. The validation ring-1 tangential error averaged +5.65 m/s. The median ring-1 distance input differed from the paired wall by 4.44 × 10⁻⁶ in normalised units, and the first two rings' slice-centroid cosine exceeded 0.99998 in all eight layers. These observations motivate the encoding arm. Ring 1 represented 0.567% of off-wall nodes across the 20 training probes. The current sampler would include about 176 ring-1 nodes per update on average on those meshes, yet their errors compete with the rest of the off-wall field loss. That motivates the supervision arm. [Verified drag diagnostic](../methodology/original-drag-diagnostic.md)

The interventions test input representation and the training objective independently. Wall-adjacent replacement locates the error in the force stencil. It cannot distinguish those mechanisms, model capacity or the use of a point sample during training and a complete mesh at inference.

## Arms

1. **Wall-distance encoding.** In the opt-in original-mesh input preparation, replace column 4 before normalisation with `asinh(sdf / d0)`, where `d0` is the median of the 720 per-training-case median ring-1 stored distances. Set only the input mean and population standard deviation for column 4 from the transformed training nodes. Preserve all other normaliser entries and apply the saved transform at inference. The model still has seven primary inputs and the production 8 × 8 position grid. Preserve the sampler, original field loss and wall normals.
2. **First-ring tangential loss.** In the opt-in original-mesh packing path, retain the ring-1 mask and the unit chordwise tangent from each node's nearest wall vertex. Carry those arrays through the existing sampled native indices without changing the sample. Add `0.25 × mean(((u_pred − u_ref) · t / σ_ux)²)` on sampled ring-1 nodes to `mean(volume MSE) + mean(surface MSE)`. Here `u_pred − u_ref` is in dimensional units after applying the original output scales and `σ_ux` is the saved training output standard deviation for `u_x`. Use zero auxiliary loss if the sample contains no ring-1 node and log its count. Keep the model, input normaliser and original optimiser unchanged.

The proposed input edit in `data/fit_original_normaliser.py`, `train_original.PackedCase.pack` and the opt-in full-mesh inference path is:

```diff
- x_model = normaliser.inputs(features.x)
+ x_encoded = features.x.copy()
+ x_encoded[:, 4] = np.arcsinh(x_encoded[:, 4] / sdf_d0)
+ x_model = distance_normaliser.inputs(x_encoded)
```

Persist `sdf_d0` with the training-derived column-4 statistics. Refit that column only on the same 720 meshes and keep the existing fit-ID and manifest checks.

The proposed objective edit in `train_original.train_original` is:

```diff
- (vol.mean() + surf.mean()).backward()
+ objective = vol.mean() + surf.mean()
+ if sampled_ring_1.any():
+     error = prediction[0, sampled_ring_1, :2] - case.y[0, sampled_ring_1, :2]
+     dimensional = error * (output_std[:2] + normaliser_eps)
+     tangential = (dimensional * sampled_tangents[sampled_ring_1]).sum(dim=-1)
+     objective = objective + 0.25 * (tangential / output_std[0]).square().mean()
+ objective.backward()
```

Implement the arms as separate opt-in treatments. Use the freeze's seed 0, the same training and validation stage digests, 32,000 sampled nodes, Adam and the same 398-epoch OneCycle schedule. Export the epoch-390 checkpoint for each arm, matching the frozen comparison epoch. Retain the old checkpoint-selection code for the ordinary training path. Compare the three fixed checkpoints using no-slip full-mesh inference on the same 80 validation cases. Keep the official test and sealed matched meshes completely excluded from training, tuning and arm selection.

## Automatic Phase 3 gate (held-out evaluation)

If at least one arm meets all validation qualification criteria above, automatically freeze the winning checkpoint and normaliser by SHA-256 and run **one** full-mesh held-out evaluation on:

1. the 200 official full-task test meshes (reusing the existing staged test partition and frozen baselines on Eureka2 scratch), and
2. the 60 sealed matched-geometry meshes (30 UIUC + 30 unseen NACA controls, reusing the existing sealed CFD references from `2026-11-23-airfrans-frozen-geometry-transfer`; zero new OpenFOAM runs).

Run independent digest and metric verification on both held-out evaluations and report the before/after comparison against the frozen baseline. If neither arm qualifies on validation, stop after the 80-case validation report without opening or scoring the test or matched meshes.

## Selection

The proposed primary metric is case-mean absolute viscous CD error. An arm qualifies if it reduces that error by at least 20% relative to the frozen validation baseline, improves the mean of the two componentwise wall-shear RMSEs, and raises neither CL MAE nor whole-off-wall velocity MSE by more than 10%. Define velocity MSE as the mean across cases of the node-weighted mean of half the squared planar velocity error norm. Use the lower viscous CD MAE among qualifying arms. Break a tie within `1e-6` by smaller CL MAE, then retain the distance arm if still tied. Report no qualifying arm if both fail. Report per-case paired error differences and the Reynolds, angle and spacing slices as descriptive checks. A single seed gives a fixed-seed treatment comparison.

The frozen validation baseline has viscous CD MAE 0.06870, mean componentwise wall-shear RMSE 47.42 m²/s², CL MAE 0.02754 and off-wall velocity MSE 7.324 m²/s². Apply thresholds to the unrounded values from the saved case records.

## Budget

The [original run](../../experiments/2026-11-20-original-mesh-transfer/runs/20261121T000542Z-7845/run.json) used 51,571 A100-seconds for 398 epochs. Two comparable runs would take about 28.7 A100-hours before any overhead from the treatments. Approved budget ceiling: **33.5 A100-hours total** (33 A100-hours for Phase 2 covering two 16-hour training allocations and up to one hour of qualification and validation, plus up to 0.5 A100-hours and 4 CPU-core-hours for the single frozen Phase 3 held-out evaluation and verification; zero new OpenFOAM runs). Measure the auxiliary path's step time during qualification. Reconcile allocations from `sacct` before launch or recovery and stop for approval if this ceiling would be exceeded.
