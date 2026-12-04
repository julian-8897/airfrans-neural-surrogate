"""Reconcile Phase 2/3 Slurm allocations and check the proposed reservations."""

import argparse
import json
from pathlib import Path

from airfoil_surrogate.cfd.accounting import LIVE
from airfoil_surrogate.gpu_budget import read_gpu_allocations

LIMITS = {
    "qualification": 30,
    "distance": 960,
    "tangential": 960,
    "validation": 30,
    "heldout": 30,
}


def budget(raw, jobs, proposed):
    allocations = read_gpu_allocations(raw)
    if allocations.keys() != jobs.keys():
        raise ValueError("tracker job IDs and the Slurm snapshot differ")
    if len(proposed) != len(set(proposed)):
        raise ValueError("duplicate proposed reservations")
    if any(role not in LIMITS for role in (*jobs.values(), *proposed)):
        raise ValueError("unknown allocation role")
    charges = {role: 0 for role in LIMITS}
    phase3_cpu = 0
    live_roles = set()
    successful_roles = set()
    attempts = {}
    for job, allocation in allocations.items():
        role = jobs[job]
        if allocation.limit_minutes > LIMITS[role]:
            raise ValueError(f"job {job} exceeds the approved {role} wall limit")
        if allocation.state in LIVE:
            live_roles.add(role)
        if allocation.succeeded:
            if role in successful_roles:
                raise ValueError(f"multiple successful allocations for {role}")
            successful_roles.add(role)
        charges[role] += allocation.charge
        attempts[job] = {
            "role": role,
            "state": allocation.state,
            "exit_code": allocation.exit_code,
            "allocated_a100_seconds": allocation.charge,
        }
    for line in raw.splitlines():
        job, allocated, requested, *_ = line.split("|")
        a = dict(pair.split("=", 1) for pair in allocated.split(",") if pair)
        r = dict(pair.split("=", 1) for pair in requested.split(",") if pair)
        if int(r["cpu"]) != 2 or (
            allocations[job].elapsed_seconds and int(a["cpu"]) != 2
        ):
            raise ValueError("unexpected diagnostic CPU allocation")
        if jobs[job] == "heldout":
            phase3_cpu += allocations[job].charge * 2
    if set(proposed) & (live_roles | successful_roles):
        raise ValueError(
            "cannot reserve another allocation for a live or successful role"
        )
    planned = {
        role: charges[role] + (LIMITS[role] * 60 if role in proposed else 0)
        for role in LIMITS
    }
    phase2 = sum(value for role, value in planned.items() if role != "heldout")
    phase3 = planned["heldout"]
    aux = planned["qualification"] + planned["validation"]
    cpu = phase3_cpu + (2 * LIMITS["heldout"] * 60 if "heldout" in proposed else 0)
    within = phase2 <= 118_800 and phase3 <= 1800 and aux <= 3600 and cpu <= 14_400
    return {
        "attempts": attempts,
        "reserved_seconds_by_role": planned,
        "phase2_a100_seconds": phase2,
        "phase3_a100_seconds": phase3,
        "phase3_cpu_core_seconds": cpu,
        "within_budget": within,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accounting", type=Path)
    parser.add_argument("--job", action="append", default=[], metavar="ID=ROLE")
    parser.add_argument("--reserve", action="append", default=[], choices=LIMITS)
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
