"""Advance the approved Stage A five-seed ensemble campaign on Eureka2."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from ensemble_budget import ROLE_SPECS, budget

from airfoil_surrogate.cfd.accounting import TERMINAL
from airfoil_surrogate.drag_ablation import write_json
from airfoil_surrogate.ensemble_train import NEW_SEEDS

SCRATCH = Path("/parallel_scratch/jc02423/airfrans-original-20261120")
OUTPUTS = SCRATCH / "checkout/outputs"
PREVIOUS = OUTPUTS / "2026-11-20-original-mesh-transfer"
MATCHED = OUTPUTS / "2026-11-23-airfrans-frozen-geometry-transfer"
ABLATION = OUTPUTS / "2026-12-04-original-viscous-drag-ablations"
RUNTIME = PREVIOUS / "20261120T231524Z-1d38/venv"
TRAIN = PREVIOUS / "20261120T235218Z-abba/train"
VALIDATION = TRAIN.parent / "validation"
TEST = PREVIOUS / "20261121T000901Z-2157/test"
COHORT = MATCHED / "20261124T140439Z-e951/campaign.json"
SEED0_DIR = ABLATION / "20261204T113500Z-b4d3/result"
DISTANCE_NORMALISER = SEED0_DIR / "normaliser.json"

ALL_ROLES = ("seed_1", "seed_2", "seed_3", "seed_4", "validation", "heldout", "verify")
TRAIN_ROLES = ("seed_1", "seed_2", "seed_3", "seed_4")

GATEWAY = (
    "ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=none"
    " -W %h:%p surrey-gateway"
)
SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=20",
    "-o",
    "ControlMaster=no",
    "-o",
    "ControlPath=none",
    "-o",
    f"ProxyCommand={GATEWAY}",
    "eureka2",
]
SACCT = [
    "sacct",
    "-X",
    "-n",
    "-P",
    "--duplicates",
    "--format=JobIDRaw,AllocTRES%256,ReqTRES%256,ElapsedRaw,TimelimitRaw,State%40,ExitCode",
]


def command(*args) -> str:
    return subprocess.check_output([str(arg) for arg in args], text=True)


def remote(*args, attempts: int = 6) -> str:
    # The Surrey gateway resets bursts of new connections (ssh exit 255); back off.
    for attempt in range(1, attempts + 1):
        try:
            return command(*SSH, shlex.join([str(arg) for arg in args]))
        except subprocess.CalledProcessError as error:
            if error.returncode != 255 or attempt == attempts:
                raise
            time.sleep(30 * attempt)


def progress(message: str) -> None:
    print(message, flush=True)


class EnsembleCampaign:
    def __init__(self, args: argparse.Namespace):
        self.experiment = args.experiment
        self.remote_out = OUTPUTS / self.experiment
        self.local_out = Path("outputs") / self.experiment
        self.control = args.control
        self.archive = SCRATCH / f"checkout-{args.revision}"
        self.revision = command("git", "rev-parse", args.revision).strip()
        self.ledger_path = self.control / "allocations.json"
        if self.ledger_path.exists():
            self.ledger = json.loads(self.ledger_path.read_text())
        else:
            self.control.mkdir(parents=True, exist_ok=True)
            self.ledger = {}
            self.save()

    def check_checkout(self) -> None:
        if (
            command("git", "branch", "--show-current").strip() != "distance-ensemble"
            or command("git", "rev-parse", "HEAD").strip() != self.revision
        ):
            raise ValueError("campaign checkout no longer matches its archived commit")

    def save(self) -> None:
        target = self.ledger_path.with_suffix(".tmp")
        target.write_text(json.dumps(self.ledger, indent=2) + "\n")
        target.replace(self.ledger_path)

    def receipt(self, role: str) -> str:
        entry = self.ledger[role]
        job = entry.get("job")
        if job is None:
            raw = remote(
                "cat", self.remote_out / entry["run"] / "submission.txt"
            ).strip()
            job = raw.partition(";")[0]
            if not job.isdecimal():
                raise ValueError(f"invalid Slurm job receipt for {role}")
            entry["job"] = job
            self.save()
        return job

    def snapshot(self, proposals=()) -> dict:
        if not self.ledger:
            raw = ""
            by_job = {}
        else:
            by_job = {self.receipt(role): role for role in self.ledger}
            job_list = ",".join(by_job)
            raw = ""
            for _ in range(6):
                raw = remote(*SACCT, "--jobs", job_list)
                if {
                    line.split("|", 1)[0] for line in raw.splitlines() if line.strip()
                } == by_job.keys():
                    break
                time.sleep(10)
        result = budget(raw, by_job, list(proposals))
        stamp = time.time_ns()
        (self.control / f"sacct-{stamp}.psv").write_text(raw)
        write_json(self.control / f"budget-{stamp}.json", result)
        if not result["within_budget"]:
            raise ValueError("approved Stage A ensemble budget would be exceeded")
        return result

    def wait(self, roles: tuple[str, ...]) -> tuple[dict, dict]:
        failures = 0
        while True:
            try:
                snap = self.snapshot()
                failures = 0
            except subprocess.CalledProcessError:
                failures += 1
                if failures >= 30:
                    raise
                time.sleep(60)
                continue
            status = {entry["role"]: entry for entry in snap["attempts"].values()}
            progress(", ".join(f"{role} {status[role]['state']}" for role in roles))
            if all(status[role]["state"] in TERMINAL for role in roles):
                return snap, status
            time.sleep(60)

    def fetch(self, role: str, *files: str) -> Path:
        active = self.local_out / self.ledger[role]["run"]
        target = active / "retained"
        target.mkdir(parents=True, exist_ok=True)
        for file in files:
            data = remote(
                "cat", self.remote_out / self.ledger[role]["run"] / "result" / file
            )
            path = target / file
            if path.exists():
                if path.read_text() != data:
                    raise ValueError(f"remote result changed after collection: {file}")
            else:
                with path.open("x") as stream:
                    stream.write(data)
        return target

    def finish(self, role: str, entry: dict, metrics=None, note: str = "") -> None:
        record = (
            Path("experiments")
            / self.experiment
            / "runs"
            / self.ledger[role]["run"]
            / "run.json"
        )
        if json.loads(record.read_text())["status"] != "running":
            return
        if metrics is not None:
            name = self.local_out / self.ledger[role]["run"] / "metrics.json"
            data = metrics | {
                "allocated_a100_seconds": entry["allocated_a100_seconds"],
                "allocated_cpu_core_seconds": entry["allocated_cpu_core_seconds"],
            }
            if name.exists() and json.loads(name.read_text()) != data:
                raise ValueError(f"stale tracker metrics for {role}")
            if not name.exists():
                write_json(name, data)
        status = "succeeded" if entry["state"] == "COMPLETED" else "failed"
        if entry["state"] == "CANCELLED":
            status = "killed"
        code = entry["exit_code"].partition(":")[0]
        progress(
            command(
                "exp",
                "end",
                self.ledger[role]["run"],
                "--status",
                status,
                "--exit-code",
                code,
                "--job",
                self.receipt(role),
                "--note",
                f"{role}. Slurm {entry['state']} {entry['exit_code']}. {note}",
            ).strip()
        )

    def _sbatch_config(self, role: str) -> str:
        if role in TRAIN_ROLES:
            return "ensemble-train-a100.sbatch"
        if role in ("validation", "heldout"):
            return "ensemble-eval-a100.sbatch"
        return "ensemble-verify-cpu.sbatch"

    def submit(
        self,
        role: str,
        args: list,
        dependency: tuple[str, ...] = (),
        seed: int | None = None,
    ) -> str:
        if role in self.ledger:
            return self.receipt(role)
        self.check_checkout()
        self.snapshot([name for name in ALL_ROLES if name not in self.ledger])
        cfg = self._sbatch_config(role)
        submit_cmd = [
            "sbatch",
            "--parsable",
            f"--time={ROLE_SPECS[role]['limit_minutes']}",
            f"--chdir={self.archive}",
            f"--job-name=airfrans-ens-{role.replace('_', '')}",
            "--export=ALL",
        ]
        if dependency:
            submit_cmd += [
                "--dependency=afterok:" + ":".join(dependency),
                "--kill-on-invalid-dep=yes",
            ]
        batch_args = [self.archive / "configs" / cfg, *args]
        exp_cmd = [
            "exp",
            "start",
            self.experiment,
            "--shell",
            "--config",
            Path("configs") / cfg,
        ]
        if seed is not None:
            exp_cmd += ["--seed", str(seed)]
        exp_cmd += [
            "--note",
            f"{role}; dependency {':'.join(dependency) or 'none'}",
            "--",
            *submit_cmd,
            *batch_args,
        ]
        exports = command(*exp_cmd)
        token = next(
            line
            for line in exports.splitlines()
            if line.startswith("export EXP_RUN_ID=")
        )
        run = shlex.split(token)[1].split("=", 1)[1]
        self.ledger[role] = {"run": run}
        self.save()
        out = self.remote_out / run
        assignments = {
            "AIRFOIL_SCRATCH": SCRATCH,
            "AIRFOIL_RUNTIME": RUNTIME,
            "EXP_EXPERIMENT": self.experiment,
            "EXP_RUN_ID": run,
            "EXP_OUT": out,
        }
        job_command = shlex.join(
            [*submit_cmd, f"--output={out}/slurm-%j.log", *(str(x) for x in batch_args)]
        )
        shell = (
            f"mkdir -p {shlex.quote(str(self.remote_out))} && "
            f"mkdir {shlex.quote(str(out))} && "
            + shlex.join(["env", *(f"{k}={v}" for k, v in assignments.items())])
            + f" {job_command} > {shlex.quote(str(out / 'submission.txt'))} && "
            + f"cat {shlex.quote(str(out / 'submission.txt'))}"
        )
        raw = remote("bash", "-c", shell).strip()
        job = raw.partition(";")[0]
        if not job.isdecimal():
            raise ValueError(f"missing Slurm job receipt for {role}")
        self.ledger[role]["job"] = job
        self.save()
        progress(f"{role} {job} registered as {run}")
        return job

    def launch(self) -> None:
        train_jobs = {}
        for seed in NEW_SEEDS:
            role = f"seed_{seed}"
            train_jobs[seed] = self.submit(
                role,
                [TRAIN, VALIDATION, DISTANCE_NORMALISER, "--seed", str(seed)],
                seed=seed,
            )
        member_args = ["--member", f"0={SEED0_DIR}"]
        for seed in NEW_SEEDS:
            role = f"seed_{seed}"
            member_args += [
                "--member",
                f"{seed}={self.remote_out / self.ledger[role]['run'] / 'result'}",
            ]
        val_job = self.submit(
            "validation",
            ["validate", VALIDATION, *member_args],
            tuple(train_jobs.values()),
        )
        val_result = self.remote_out / self.ledger["validation"]["run"] / "result"
        held_job = self.submit(
            "heldout",
            ["heldout", val_result, TEST, COHORT],
            (val_job,),
        )
        held_result = self.remote_out / self.ledger["heldout"]["run"] / "result"
        self.submit(
            "verify",
            [val_result, TEST, COHORT, held_result],
            (held_job,),
        )

    def close(self) -> None:
        accounting, status = self.wait(ALL_ROLES)
        for seed in NEW_SEEDS:
            role = f"seed_{seed}"
            metrics = None
            if status[role]["state"] == "COMPLETED":
                retained = self.fetch(
                    role, "member.json", "selection.json", "metrics.jsonl"
                )
                metrics = json.loads((retained / "member.json").read_text())
                metrics["epochs"] = len(
                    (retained / "metrics.jsonl").read_text().splitlines()
                )
            self.finish(role, status[role], metrics)

        val_retained = None
        if status["validation"]["state"] == "COMPLETED":
            val_retained = self.fetch(
                "validation",
                "freeze.json",
                "calibration.json",
                "summary.json",
                "metrics.json",
            )
        self.finish(
            "validation",
            status["validation"],
            json.loads((val_retained / "metrics.json").read_text())
            if val_retained
            else None,
        )

        held_retained = None
        if status["heldout"]["state"] == "COMPLETED":
            held_retained = self.fetch(
                "heldout", "freeze.json", "summary.json", "metrics.json"
            )
        self.finish(
            "heldout",
            status["heldout"],
            json.loads((held_retained / "metrics.json").read_text())
            if held_retained
            else None,
        )

        ver_retained = None
        if status["verify"]["state"] == "COMPLETED":
            ver_retained = self.fetch("verify", "verification.json", "metrics.json")
        self.finish(
            "verify",
            status["verify"],
            json.loads((ver_retained / "metrics.json").read_text())
            if ver_retained
            else None,
        )

        if not all(
            status[role]["state"] == "COMPLETED" and status[role]["exit_code"] == "0:0"
            for role in ALL_ROLES
        ):
            raise ValueError("campaign stopped before all approved stages succeeded")

        final_account = self.control / "accounting.json"
        if final_account.exists():
            if json.loads(final_account.read_text()) != accounting:
                raise ValueError("settled accounting changed while closing")
        else:
            write_json(final_account, accounting)

        from report_ensemble import generate

        report = self.control / "report"
        if not report.exists():
            with tempfile.TemporaryDirectory(dir=self.control) as work:
                staged = Path(work) / "report"
                generate(val_retained, held_retained, final_account, staged)
                staged.rename(report)

        summary = json.loads((held_retained / "summary.json").read_text())
        off = summary["cohorts"]["official"]["ensemble"]
        ood_cd = summary["ood"]["cd"]["auroc"]
        ood_cl = summary["ood"]["cl"]["auroc"]
        verdict = (
            f"Completed 5-seed asinh ensemble (verified 260 held-out cases). "
            f"Official ensemble CL MAE {off['cl_mae']:.5f}, CD MAE {off['cd_mae']:.5f} "
            f"(rho {off['cd_spearman']:.4f}); "
            f"UIUC vs NACA AUROC CL {ood_cl:.3f}, CD {ood_cd:.3f}."
        )
        progress(
            command(
                "exp",
                "verdict",
                self.experiment,
                "--status",
                "complete",
                "--text",
                verdict,
            ).strip()
        )
        progress(command("exp", "validate").strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="registered exp experiment ID")
    parser.add_argument(
        "revision", help="committed short revision archived under scratch"
    )
    parser.add_argument("control", type=Path)
    parser.add_argument(
        "--submit-only",
        action="store_true",
        help="submit all dependent Slurm jobs and exit without waiting",
    )
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    args.control.parent.mkdir(parents=True, exist_ok=True)
    with args.control.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = EnsembleCampaign(args)
        campaign.launch()
        if not args.submit_only:
            campaign.close()


if __name__ == "__main__":
    main()
