# Decision records

Each **[agree]** item in [PLAN.md](../../PLAN.md) is settled here, with the user, before the first reported run that depends on it. Use one file per decision, named `YYYY-MM-DD-<slug>.md`. Records are append-only: to change a decision, write a new record that supersedes the old one and link the two.

## Index

| Item | PLAN.md section | Status | Record |
|---|---|---|---|
| Prototype data: AirfRANS_remeshed (reported-run data still open) | Data | accepted | [2026-11-17](2026-11-17-prototype-data-remeshed.md) |
| Leakage check and shape-held-out split | Data | accepted for this study | [2026-11-20](2026-11-20-reported-airfrans-data.md) |
| Data for reported runs (official processed vs remeshed) | Data | accepted for this study | [2026-11-20](2026-11-20-reported-airfrans-data.md) |
| Out-of-family set selection rule | Data | accepted for this study | [2026-11-20](2026-11-20-matched-airfoil-cohorts.md) |
| Solver reproduction tolerance (CL, CD, surface pressure) | Solver reproduction | accepted for this study | [2026-11-20](2026-11-20-openfoam-reproduction.md) |
| Reference-mesh exception and requalification allocation | Solver reproduction and Compute budget | accepted for three reference cases | [2026-11-23](2026-11-23-reference-mesh-requalification.md) |
| Architectures and hyperparameters for reported runs | Models | accepted for this study | [2026-11-20](2026-11-20-original-transolver-training.md) |
| Metric set and which runs count | Evaluation harness | accepted for this study | [2026-11-20](2026-11-20-original-transfer-measures.md) |
| Design-loop objectives (A lift-led, B CL/CD) | Design loop (Q3) | open | |
| Compute budget (GPU and OpenFOAM node-hours) | Compute budget | accepted for this study | [2026-11-20](2026-11-20-original-transfer-budget.md) |
| Cumulative CPU cap for matched transfer | Compute budget | revised from 600 to 675 CPU-core-hours | [2026-11-23](2026-11-23-matched-cpu-cap.md) |
| Matched timeout recovery and cumulative cap | Compute budget | approved 45-minute retries and 710 CPU-core-hours | [2026-11-23](2026-11-23-matched-timeout-recovery.md) |
| Final UIUC timeout recovery | Compute budget | approved one 50-minute retry and 725 cumulative CPU-core-hours | [2026-11-24](2026-11-24-final-uiuc-recovery.md) |
| Original-mesh viscous-drag diagnostic | Evaluation harness and Compute budget | approved development-only diagnosis, up to 0.5 A100-hours and 4 CPU-core-hours | [2026-12-01](2026-12-01-original-drag-diagnostic.md) |
| Phase 2 viscous-drag ablations and gated Phase 3 evaluation | Models, Evaluation harness and Compute budget | accepted (2026-12-04): 2 decoupled arms + auto single-shot Phase 3 if qualified, 33.5 A100-h cap | [2026-12-01](2026-12-01-viscous-drag-phase-2.md) |
| Five-seed `asinh` ensemble and uncertainty calibration (Stage A) | Models, Evaluation harness and Compute budget | proposed (2026-12-08): reuse seed 0 + train seeds 1–4, 66 A100-h and 8 CPU-core-h cap | [2026-12-08](2026-12-08-distance-ensemble.md) |

## Template

```markdown
# <Decision title>

- Date: YYYY-MM-DD
- Status: accepted | superseded by <link>
- PLAN.md item: <section>

## Decision
<one or two sentences>

## Options considered
- <option>: <main trade-off>

## Rationale
<why this option; assumptions it rests on>

## Evidence
<checks, exp run IDs, references>

## What would change it
<observation that would reopen this decision>
```

The approved original-mesh hardware pilot is scoped separately from the reported-run decisions. [Pilot decision](2026-11-17-original-a100-pilot.md)

The [original-mesh Transolver and geometry-transfer protocol](../methodology/original-mesh-transfer-protocol.md) bundles the decisions for a one-seed, full-task study and was approved on 2026-11-20.
