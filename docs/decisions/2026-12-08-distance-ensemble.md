# Five-seed `asinh` distance-encoded Transolver ensemble and uncertainty calibration

- Date: 2026-12-08
- Status: **accepted** (approved 2026-12-08: reuse seed-0 `model.pt`, train seeds 1–4, 66.0 A100-h and 8 CPU-core-h cap; verify completed results with Codex and Claude)
- PLAN.md items: Models, Evaluation harness, Compute budget (Stage A of Q2/Q3 uncertainty-guided design roadmap)

## Decision

Lock in the `asinh(sdf / d0)` wall-distance representation selected in [2026-12-01-viscous-drag-phase-2.md](2026-12-01-viscous-drag-phase-2.md) and form a five-seed original-mesh Transolver ensemble on the AirfRANS full task by reusing the verified seed-0 run (`20261204T113500Z-b4d3`) and training four new seeds (`1, 2, 3, 4`). Use each seed's validation-selected checkpoint (`model.pt`), calibrate ensemble uncertainty and abstention thresholds strictly on the 80 validation meshes, and run one frozen, independently verified evaluation across the 200 official test meshes and 60 sealed matched UIUC/NACA meshes with zero new OpenFOAM simulations. Cap total compute at **66.0 A100-hours and 8 CPU-core-hours**.

## Options considered

- **Five-seed `asinh` ensemble reusing seed 0 (recommended):** Directly delivers calibrated `σ_CL`, `σ_CD` (pressure and viscous) and spatial field `σ(x)` needed for OOD gating and the Q3 uncertainty-guided design loop, while reusing the 14.3 A100-h already spent on seed 0.
- **Run a combined `asinh` + light ring-1 tangential loss check first (~14.5 A100-h):** Could test whether combining both Phase 2 mechanisms reduces the residual `−0.0068` viscous bias at fixed operating conditions, at the cost of delaying the ensemble and design loop (declined by user on 2026-12-08).
- **Fixed epoch 390 vs validation-selected `model.pt` per seed:** Pinning epoch 390 matches the Phase 2/3 ablation comparison epoch, whereas `model.pt` follows the standard validation selection rule from [2026-11-20-original-transolver-training.md](2026-11-20-original-transolver-training.md) (on seed 0, `model.pt` is epoch 398 with validation score `0.003347` vs `0.003365` at epoch 390, and is already retained on scratch). Using `model.pt` avoids arbitrary epoch pinning across independent seeds.

## Rationale

The Phase 2/3 campaign showed that `asinh(sdf / d0)` reduces total drag MAE by 9–14× across all three held-out cohorts while keeping lift accuracy intact, yet fixed-operating-point shape-to-shape drag ranking remains near zero (`ρ = −0.056` NACA, `−0.067` UIUC). Building an ensemble next turns that known boundary into an explicit uncertainty signal: we can measure whether ensemble spread `σ` detects out-of-family UIUC airfoils, flags high-error drag predictions, and calibrates a conservative penalty `κ*` before spending OpenFOAM compute on Q3 closed-loop design.

## Protocol

1. **Pinned inputs and training (seeds 1–4):**
   - Reuse the pinned 720-case training stage (`9e868b6acee5a4c9a59bcbacb1d7ed6e6ef321ba670097ee71c78ff5c3a7aa6d`), 80-case validation stage (`58ea034429cdd3eebf50e900fe1bbf1aebd0d9c99ba37604c511300d43308881`), and training-only `asinh(sdf / d0)` normaliser (`d0 = 2.1011918544694263 × 10⁻⁶`, SHA-256 `d6dd700eb239e4b50c63ac7823243c60fe079c6b4a0a09c3a072e2140b594168`).
   - Identical Transolver architecture (`in_dim=7, out_dim=4, n_hidden=256, n_layers=8, n_head=8, mlp_ratio=2, slice_num=32, ref=8`), 398 epochs, Adam `lr = 1e-3`, OneCycleLR, 32,000 sampled nodes per step, atomic per-epoch `resume.pt`, and validation every 10 epochs plus epoch 398.
   - Each seed `s ∈ {1, 2, 3, 4}` sets independent weight initialisation and sampling via `OriginalTrainConfig(seed=s)` and exports its validation-selected `model.pt` and `selection.json`.
   - Reuse seed 0's retained `model.pt` (epoch 398, validation score `0.003347`, SHA-256 `784e59d48a6e1e1241863b196c4495ab4bba93880047dc978cdc647ef64a75d7`) and `selection.json` from `20261204T113500Z-b4d3/result` on Eureka2 scratch (verified by SHA-256 against `selection.json` and `normaliser.json`).

2. **Ensemble aggregation and validation-only calibration (80 cases):**
   - Run full-mesh, no-slip-clamped inference for all five frozen `model.pt` checkpoints on the 80 validation meshes.
   - Define ensemble mean prediction as the average across the five members (`M = 5`), and member spread `σ` as the sample standard deviation (`ddof = 1`). Because `OriginalForceSimulation` is linear in `(u, p)` at fixed mesh and viscosity, the integrated force of the mean field equals the mean of the five integrated member forces; pin this as a numerical invariant test.
   - Fit scalar variance calibration factors (z-score RMS scaling for `CL` and `CD`) and candidate OOD/abstention thresholds strictly on the 80 validation cases. Freeze the five checkpoint digests, normaliser digest and validation calibration artefact by SHA-256 before opening held-out meshes.

3. **Frozen held-out evaluation and verification (260 cases, zero new CFD):**
   - Run one full-mesh five-seed evaluation on the 200 staged official test meshes and the 60 sealed matched-geometry meshes (`2026-11-23-airfrans-frozen-geometry-transfer`, 30 unseen NACA + 30 UIUC).
   - Report per-seed mean ± std and ensemble-mean accuracy (fields, wall-shear RMSE, `CL`, total/pressure/viscous `CD`, Spearman ρ), uncertainty calibration (error–`σ` Spearman ρ, empirical 68% and 95% interval coverage, risk–coverage abstention curves), and UIUC-vs-NACA OOD separation AUROC.
   - Run an independent digest and metric verification pass regenerating all summary tables from retained predictions before reporting.

## Budget

- **Training (4 seeds):** Seed 0 of the distance arm took 51,470 A100-seconds (14.30 A100-hours). Reserving 16 A100-hours per seed covers 64.0 A100-hours maximum (~57.2 A100-hours expected).
- **Evaluation and verification (5 seeds × 340 meshes):** Seed-0 evaluation + verification on 260 meshes took 991 A100-seconds (0.28 A100-hours) and 1,982 CPU-core-seconds. Reserving up to **2.0 A100-hours and 8 CPU-core-hours** covers validation calibration, held-out 5-seed inference and independent verification.
- **Total proposed ceiling:** **66.0 A100-hours and 8 CPU-core-hours**, zero new OpenFOAM runs. Reconcile all allocations via `sacct` before launching or recovering any job, and stop for approval if this ceiling would be exceeded.

## Evidence

- Seed-0 distance run and verified Phase 2/3 results: [drag-ablation-campaign.md](../methodology/drag-ablation-campaign.md#verified-results-2026-12-05) (`2026-12-04-original-viscous-drag-ablations`).
- Sealed matched CFD cohort: [2026-11-23-airfrans-frozen-geometry-transfer](../../experiments/2026-11-23-airfrans-frozen-geometry-transfer/experiment.json).

## What would change it

- Any seed failing with non-finite loss or diverging substantially in validation score (stop and inspect before held-out evaluation).
- If Stage A shows that ensemble `σ` does not correlate with error or separate UIUC from NACA, revisit uncertainty representation (e.g. local wall-layer spread or feature-space distance) in the Stage B Q3 design-loop decision record before spending OpenFOAM verification budget.

## Deviation recorded 2026-12-11

The stop-and-inspect rule above was not applied. `scripts/run_ensemble_campaign.py` submitted the held-out job with `afterok` on validation, so held-out evaluation ran as soon as validation finished (13:01 UTC, 2026-12-10). Seeds 1–4 diverged substantially from seed 0 in validation score (`0.00664`, `0.00633`, `0.00669`, `0.00791` against `0.00335`), which should have triggered an inspection before the 260 held-out cases were opened. No held-out data entered training, checkpoint selection or calibration: the validation freeze was written before the held-out job started, and independent Codex and Claude audits confirmed it. The held-out cohorts have nevertheless been consumed by an ensemble that the protocol would have paused, and any follow-up that changes training in response to these results must be selected on validation only.
