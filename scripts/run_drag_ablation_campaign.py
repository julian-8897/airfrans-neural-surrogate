"""Advance the approved drag campaign using registered, budgeted Slurm dependencies."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from drag_ablation_budget import LIMITS, budget

from airfoil_surrogate.cfd.accounting import TERMINAL
from airfoil_surrogate.drag_ablation import (
    ARMS,
    STAGE_DIGESTS,
    TRAINING_LIMIT,
    write_json,
)

EXPERIMENT = "2026-12-04-original-viscous-drag-ablations"
SCRATCH = Path("/parallel_scratch/jc02423/airfrans-original-20261120")
OUTPUTS = SCRATCH / "checkout/outputs"
PREVIOUS = OUTPUTS / "2026-11-20-original-mesh-transfer"
MATCHED = OUTPUTS / "2026-11-23-airfrans-frozen-geometry-transfer"
REMOTE_OUT = OUTPUTS / EXPERIMENT
LOCAL_OUT = Path("outputs") / EXPERIMENT
RUNTIME = PREVIOUS / "20261120T231524Z-1d38/venv"
TRAIN = PREVIOUS / "20261120T235218Z-abba/train"
VALIDATION = TRAIN.parent / "validation"
BASELINE = PREVIOUS / "20261121T000542Z-7845/training"
BASELINES = PREVIOUS / "20261120T235221Z-fd04/baselines.json"
FREEZE = PREVIOUS / "20261121T000901Z-2157/frozen.json"
DIAGNOSTIC = (
    OUTPUTS
    / "2026-12-01-original-viscous-drag-diagnostic"
    / "20261201T132635Z-cba4/diagnostic"
)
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


def command(*args):
    return subprocess.check_output([str(arg) for arg in args], text=True)


def remote(*args):
    return command(*SSH, shlex.join([str(arg) for arg in args]))


def progress(message):
    print(message, flush=True)


class Campaign:
    def __init__(self, args):
        self.control = args.control
        self.archive = SCRATCH / f"checkout-{args.revision}"
        self.revision = command("git", "rev-parse", args.revision).strip()
        self.check_checkout()
        self.ledger_path = self.control / "allocations.json"
        if self.ledger_path.exists():
            self.ledger = json.loads(self.ledger_path.read_text())
        else:
            self.control.mkdir(parents=True, exist_ok=False)
            self.ledger = {"qualification": {"run": args.qualifier, "job": args.job}}
            self.save()
        if self.ledger["qualification"] != {"run": args.qualifier, "job": args.job}:
            raise ValueError("qualification receipt differs from the saved campaign")

    def check_checkout(self):
        if (
            command("git", "branch", "--show-current").strip()
            != "viscous-drag-diagnosis"
            or command("git", "rev-parse", "HEAD").strip() != self.revision
        ):
            raise ValueError(
                "campaign checkout no longer matches its registered archive"
            )

    def save(self):
        target = self.ledger_path.with_suffix(".tmp")
        write_json(target, self.ledger)
        target.replace(self.ledger_path)

    def receipt(self, role):
        entry = self.ledger[role]
        job = entry.get("job")
        if job is None:
            raw = remote("cat", REMOTE_OUT / entry["run"] / "submission.txt").strip()
            job = raw.partition(";")[0]
            if not job.isdecimal():
                raise ValueError(f"invalid Slurm job receipt for {role}")
            entry["job"] = job
            self.save()
        return job

    def snapshot(self, proposals=()):
        by_job = {self.receipt(role): role for role in self.ledger}
        job_list = ",".join(by_job)
        for _ in range(6):
            raw = remote(*SACCT, "--jobs", job_list)
            if {line.split("|", 1)[0] for line in raw.splitlines()} == by_job.keys():
                break
            time.sleep(10)
        result = budget(raw, by_job, list(proposals))
        stamp = time.time_ns()
        (self.control / f"sacct-{stamp}.psv").write_text(raw)
        write_json(self.control / f"budget-{stamp}.json", result)
        if not result["within_budget"]:
            raise ValueError("approved campaign budget would be exceeded")
        return result

    def wait(self, roles):
        failures = 0
        while True:
            try:
                snapshot = self.snapshot()
                failures = 0
            except subprocess.CalledProcessError:
                failures += 1
                if failures >= 20:
                    raise
                time.sleep(60)
                continue
            status = {entry["role"]: entry for entry in snapshot["attempts"].values()}
            progress(", ".join(f"{role} {status[role]['state']}" for role in roles))
            if all(status[role]["state"] in TERMINAL for role in roles):
                return snapshot, status
            time.sleep(60)

    def fetch(self, role, *files):
        active = LOCAL_OUT / self.ledger[role]["run"]
        target = active / "retained"
        target.mkdir(exist_ok=True)
        for file in files:
            data = remote(
                "cat", REMOTE_OUT / self.ledger[role]["run"] / "result" / file
            )
            path = target / file
            if path.exists():
                if path.read_text() != data:
                    raise ValueError(f"remote result changed after collection: {file}")
            else:
                with path.open("x") as stream:
                    stream.write(data)
        return target

    def finish(self, role, entry, metrics=None, note=""):
        record = (
            Path("experiments")
            / EXPERIMENT
            / "runs"
            / self.ledger[role]["run"]
            / "run.json"
        )
        if json.loads(record.read_text())["status"] != "running":
            return
        if metrics is not None:
            name = LOCAL_OUT / self.ledger[role]["run"] / "metrics.json"
            data = metrics | {"allocated_a100_seconds": entry["allocated_a100_seconds"]}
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

    def submit(self, role, args, dependency=()):
        if role in self.ledger:
            return self.receipt(role)
        self.check_checkout()
        roles = ("distance", "tangential", "validation", "heldout")
        self.snapshot([name for name in roles if name not in self.ledger])
        cfg = (
            "drag-ablation-a100.sbatch"
            if role in ("distance", "tangential")
            else "drag-ablation-eval.sbatch"
        )
        submit = [
            "sbatch",
            "--parsable",
            f"--time={LIMITS[role]}",
            f"--chdir={self.archive}",
            f"--job-name=airfrans-drag-{role}",
            "--export=ALL",
        ]
        if dependency:
            submit += [
                "--dependency=afterok:" + ":".join(dependency),
                "--kill-on-invalid-dep=yes",
            ]
        batch_args = [self.archive / "configs" / cfg, *args]
        exports = command(
            "exp",
            "start",
            EXPERIMENT,
            "--shell",
            "--config",
            Path("configs") / cfg,
            "--seed",
            "0",
            "--note",
            f"{role}; dependency {':'.join(dependency) or 'none'}",
            "--",
            *submit,
            *batch_args,
        )
        token = next(
            line
            for line in exports.splitlines()
            if line.startswith("export EXP_RUN_ID=")
        )
        run = shlex.split(token)[1].split("=", 1)[1]
        self.ledger[role] = {"run": run}
        self.save()
        out = REMOTE_OUT / run
        assignments = {
            "AIRFOIL_SCRATCH": SCRATCH,
            "AIRFOIL_RUNTIME": RUNTIME,
            "EXP_EXPERIMENT": EXPERIMENT,
            "EXP_RUN_ID": run,
            "EXP_OUT": out,
        }
        job_command = shlex.join(
            [*submit, f"--output={out}/slurm-%j.log", *(str(x) for x in batch_args)]
        )
        shell = (
            f"mkdir {shlex.quote(str(out))} && "
            + shlex.join(["env", *(f"{k}={v}" for k, v in assignments.items())])
            + f" {job_command} > {shlex.quote(str(out / 'submission.txt'))} && "
            + f"cat {shlex.quote(str(out / 'submission.txt'))}"
        )
        # Reconcile the saved run ID with the remote receipt after SSH failure.
        raw = remote("bash", "-c", shell).strip()
        job = raw.partition(";")[0]
        if not job.isdecimal():
            raise ValueError(f"missing Slurm job receipt for {role}")
        self.ledger[role]["job"] = job
        self.save()
        progress(f"{role} {job} registered as {run}")
        return job

    def launch(self):
        _, status = self.wait(("qualification",))
        self.check_checkout()
        if status["qualification"]["state"] != "COMPLETED":
            self.finish("qualification", status["qualification"])
            raise ValueError("qualification failed on Slurm")
        qual_dir = self.fetch("qualification", "qualification.json")
        proof = json.loads((qual_dir / "qualification.json").read_text())
        self.finish(
            "qualification",
            status["qualification"],
            {
                "fits_reservations": proof["fits_reservations"],
                "tangential_overhead_fraction": proof["tangential_overhead_fraction"],
                **{
                    f"{key}_seconds_per_step": value
                    for key, value in proof["seconds_per_step"].items()
                },
                **{
                    f"{key}_projected_seconds": value
                    for key, value in proof["projected_seconds"].items()
                },
            },
        )
        if (
            proof["fits_reservations"] is not True
            or proof["stages"] != STAGE_DIGESTS
            or set(proof["projected_seconds"]) != set(ARMS)
            or any(
                not 0 < value <= TRAINING_LIMIT
                for value in proof["projected_seconds"].values()
            )
        ):
            raise ValueError(
                "the qualification does not support the approved training reservations"
            )
        qual = REMOTE_OUT / self.ledger["qualification"]["run"] / "result"
        training = {
            arm: self.submit(
                arm,
                [
                    TRAIN,
                    VALIDATION,
                    BASELINE / "normaliser.json",
                    "--arm",
                    arm,
                    "--qualification",
                    qual,
                ],
            )
            for arm in ("distance", "tangential")
        }
        arm_dirs = [REMOTE_OUT / self.ledger[arm]["run"] / "result" for arm in training]
        validation = self.submit(
            "validation",
            [
                "validation",
                VALIDATION,
                DIAGNOSTIC,
                BASELINE,
                BASELINES,
                FREEZE,
                *arm_dirs,
            ],
            tuple(training.values()),
        )
        self.submit(
            "heldout",
            [
                "heldout",
                REMOTE_OUT / self.ledger["validation"]["run"] / "result",
                FREEZE.parent / "test",
                MATCHED / "20261124T140439Z-e951/campaign.json",
                PREVIOUS / "20261121T000903Z-5494/test",
                MATCHED / "20261124T140621Z-5177/transfer",
            ],
            (validation,),
        )

    def close(self):
        accounting, status = self.wait(
            ("distance", "tangential", "validation", "heldout")
        )
        for role in ("distance", "tangential"):
            metrics = None
            if status[role]["state"] == "COMPLETED":
                retained = self.fetch(role, "fixed-epoch.json", "metrics.jsonl")
                metrics = json.loads((retained / "fixed-epoch.json").read_text())
                metrics["epochs"] = len(
                    (retained / "metrics.jsonl").read_text().splitlines()
                )
            self.finish(role, status[role], metrics)
        val_state = status["validation"]
        no_qualifier = (
            val_state["state"] == "FAILED" and val_state["exit_code"] == "4:0"
        )
        val, final = None, None
        if val_state["state"] == "COMPLETED" or no_qualifier:
            val = self.fetch(
                "validation", "cases.jsonl", "decision.json", "metrics.json"
            )
        self.finish(
            "validation",
            val_state,
            json.loads((val / "metrics.json").read_text()) if val else None,
            "Exit 4 records the negative selection and blocks held-out allocation."
            if no_qualifier
            else "",
        )
        if status["heldout"]["state"] == "COMPLETED":
            final = self.fetch(
                "heldout",
                "freeze.json",
                "summary.json",
                "verification.json",
                "metrics.json",
            )
        self.finish(
            "heldout",
            status["heldout"],
            json.loads((final / "metrics.json").read_text()) if final else None,
            "Queued behind the validation gate and cancelled before allocation."
            if no_qualifier
            else "",
        )
        if val is None or (not no_qualifier and final is None):
            raise ValueError("campaign stopped before its approved terminal evidence")
        if no_qualifier and status["heldout"]["allocated_a100_seconds"]:
            raise ValueError("held-out compute was allocated despite the negative gate")
        final_account = self.control / "accounting.json"
        if final_account.exists():
            if json.loads(final_account.read_text()) != accounting:
                raise ValueError(
                    "settled accounting changed while closing the campaign"
                )
        else:
            write_json(final_account, accounting)
        from report_drag_ablation import generate

        report = self.control / "report"
        if not report.exists():
            with tempfile.TemporaryDirectory(dir=self.control) as work:
                staged = Path(work) / "report"
                generate(val, final, final_account, staged)
                staged.rename(report)
        winner = json.loads((val / "decision.json").read_text())["winner"]
        result = (
            f"Validation selected {winner}. Verified one 260-case held-out evaluation."
            if winner
            else (
                "Neither fixed-epoch arm qualified on the 80 validation meshes. "
                "The held-out job was cancelled without allocation."
            )
        )
        progress(
            command(
                "exp", "verdict", EXPERIMENT, "--status", "complete", "--text", result
            ).strip()
        )
        progress(command("exp", "validate").strip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "revision", help="committed revision already archived under the scratch root"
    )
    p.add_argument("qualifier", help="registered qualification run ID")
    p.add_argument("job", help="Slurm qualification job ID")
    p.add_argument("control", type=Path)
    args = p.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    args.control.parent.mkdir(parents=True, exist_ok=True)
    with args.control.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = Campaign(args)
        campaign.launch()
        campaign.close()


if __name__ == "__main__":
    main()
