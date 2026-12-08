"""Reconcile Stage A five-seed ensemble Slurm allocations against approved caps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from airfoil_surrogate.cfd.accounting import LIVE, TERMINAL

# Approved limits in minutes, GPU count and CPU count per role.
ROLE_SPECS = {
    "seed_1": {"limit_minutes": 960, "gpus": 1, "cpus": 2},
    "seed_2": {"limit_minutes": 960, "gpus": 1, "cpus": 2},
    "seed_3": {"limit_minutes": 960, "gpus": 1, "cpus": 2},
    "seed_4": {"limit_minutes": 960, "gpus": 1, "cpus": 2},
    "validation": {"limit_minutes": 45, "gpus": 1, "cpus": 2},
    "heldout": {"limit_minutes": 75, "gpus": 1, "cpus": 2},
    "verify": {"limit_minutes": 60, "gpus": 0, "cpus": 4},
}
EVAL_ROLES = ("validation", "heldout", "verify")
MAX_A100_SECONDS = 66 * 3600  # 237,600 s
MAX_EVAL_CPU_CORE_SECONDS = 8 * 3600  # 28,800 s


def _tres(raw: str) -> dict[str, int]:
    result = {}
    for item in raw.split(","):
        if "=" in item:
            key, value = item.split("=", 1)
            if value.isdecimal():
                result[key] = int(value)
    return result


def _a100_count(tres: dict[str, int], expected: int) -> int:
    if expected == 0:
        if tres.get("gres/gpu", 0) or tres.get("gres/gpu:a100", 0):
            raise ValueError("CPU-only verify role must not request or allocate GPUs")
        return 0
    if tres.get("gres/gpu") != expected or tres.get("gres/gpu:a100") != expected:
        raise ValueError(f"expected {expected} full A100 GPU, got {tres}")
    return expected


def budget(raw: str, jobs: dict[str, str], proposed: list[str]) -> dict:
    if len(proposed) != len(set(proposed)):
        raise ValueError("duplicate proposed reservations")
    if any(role not in ROLE_SPECS for role in (*jobs.values(), *proposed)):
        raise ValueError("unknown allocation role")

    parsed = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) != 7:
            raise ValueError(f"unexpected sacct row: {line!r}")
        job_id, alloc_raw, req_raw, elapsed_raw, limit_raw, state_raw, exit_code = (
            value.strip() for value in fields
        )
        if not job_id.isdecimal():
            continue
        if job_id in parsed:
            raise ValueError(f"duplicate sacct row for job {job_id}")
        state = state_raw.split()[0]
        if state not in LIVE | TERMINAL:
            raise ValueError(f"unexpected Slurm state {state_raw!r} for job {job_id}")
        parsed[job_id] = {
            "allocated": _tres(alloc_raw),
            "requested": _tres(req_raw),
            "elapsed_seconds": int(elapsed_raw),
            "limit_minutes": int(limit_raw) if limit_raw.isdecimal() else -1,
            "state": state,
            "exit_code": exit_code,
        }

    if parsed.keys() != jobs.keys():
        raise ValueError("tracker job IDs and the Slurm snapshot differ")

    a100_charges = {role: 0 for role in ROLE_SPECS}
    cpu_charges = {role: 0 for role in ROLE_SPECS}
    live_roles = set()
    successful_roles = set()
    attempts = {}

    for job_id, row in parsed.items():
        role = jobs[job_id]
        spec = ROLE_SPECS[role]
        if row["limit_minutes"] <= 0 or row["limit_minutes"] > spec["limit_minutes"]:
            raise ValueError(f"job {job_id} exceeds the approved {role} wall limit")
        req_gpus = _a100_count(row["requested"], spec["gpus"])
        if row["requested"].get("cpu") != spec["cpus"]:
            raise ValueError(f"unexpected CPU request for {role} job {job_id}")
        if row["elapsed_seconds"]:
            _a100_count(row["allocated"], spec["gpus"])
            if row["allocated"].get("cpu") != spec["cpus"]:
                raise ValueError(f"unexpected CPU allocation for {role} job {job_id}")

        state = row["state"]
        succeeded = state == "COMPLETED" and row["exit_code"] == "0:0"
        if state in LIVE:
            live_roles.add(role)
        if succeeded:
            if role in successful_roles:
                raise ValueError(f"multiple successful allocations for {role}")
            successful_roles.add(role)

        charge_seconds = (
            row["limit_minutes"] * 60 if state in LIVE else row["elapsed_seconds"]
        )
        a100_s = charge_seconds * req_gpus
        cpu_s = charge_seconds * spec["cpus"]
        a100_charges[role] += a100_s
        cpu_charges[role] += cpu_s
        attempts[job_id] = {
            "role": role,
            "state": state,
            "exit_code": row["exit_code"],
            "allocated_a100_seconds": a100_s,
            "allocated_cpu_core_seconds": cpu_s,
        }

    if set(proposed) & (live_roles | successful_roles):
        raise ValueError(
            "cannot reserve another allocation for a live or successful role"
        )

    planned_a100 = {
        role: a100_charges[role]
        + (
            ROLE_SPECS[role]["limit_minutes"] * 60 * ROLE_SPECS[role]["gpus"]
            if role in proposed
            else 0
        )
        for role in ROLE_SPECS
    }
    planned_cpu = {
        role: cpu_charges[role]
        + (
            ROLE_SPECS[role]["limit_minutes"] * 60 * ROLE_SPECS[role]["cpus"]
            if role in proposed
            else 0
        )
        for role in ROLE_SPECS
    }
    total_a100 = sum(planned_a100.values())
    eval_cpu = sum(planned_cpu[role] for role in EVAL_ROLES)
    within = total_a100 <= MAX_A100_SECONDS and eval_cpu <= MAX_EVAL_CPU_CORE_SECONDS
    return {
        "attempts": attempts,
        "reserved_a100_seconds_by_role": planned_a100,
        "reserved_cpu_core_seconds_by_role": planned_cpu,
        "total_a100_seconds": total_a100,
        "eval_cpu_core_seconds": eval_cpu,
        "within_budget": within,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accounting", type=Path)
    parser.add_argument("--job", action="append", default=[], metavar="ID=ROLE")
    parser.add_argument("--reserve", action="append", default=[], choices=ROLE_SPECS)
    args = parser.parse_args()
    jobs = dict(item.split("=", 1) for item in args.job)
    if len(jobs) != len(args.job):
        parser.error("duplicate job ID")
    result = budget(args.accounting.read_text(), jobs, args.reserve)
    print(json.dumps(result, indent=2))
    if not result["within_budget"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
