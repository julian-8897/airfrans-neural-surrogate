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
