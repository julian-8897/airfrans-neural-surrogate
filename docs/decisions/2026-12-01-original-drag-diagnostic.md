# Development-only viscous drag diagnosis

Status: approved, 2026-12-01

The study uses only the frozen seed-0 epoch-390 original-mesh Transolver, its normaliser, 20 Re/AoA-stratified training cases and all 80 validation cases. It measures force counterfactuals, field and skin-friction profiles, normalised input separation and slice overlap as specified in the [diagnostic protocol](../methodology/original-drag-diagnostic.md).

The total Eureka2 cap is 0.5 A100-hours and 4 CPU-core-hours including recovery. Reconcile allocation with Slurm and retain the accounting in `exp`. The official test and matched UIUC/NACA partitions stay isolated. The current allocation covers diagnostic inference and post-processing. Phase 2 changes to training need a separate decision after the diagnostic.
