"""Bounded follow-up queue. Uses the reviewed grid, never pending grades or test data."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from . import substitution as exp

STOP = Path("STOP")


def run(seed, jobs):
    remaining = []
    for job in jobs:
        ns, kind = job.split(".")
        if not (exp.folder(seed, int(ns), kind) / "evaluation.json").exists():
            remaining.append(job)
    if remaining and not STOP.exists():
        print(time.ctime(), "Starting follow-up", seed, remaining, flush=True)
        sizes = sorted({int(job.split(".")[0]) for job in remaining})
        subprocess.run(
            [
                sys.executable,
                "-m",
                "supervision.substitution_rl",
                "--seed",
                str(seed),
                "--sizes",
                *map(str, sizes),
                "--jobs",
                *remaining,
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--after", help="Existing tmux session with the main runs")
    args = parser.parse_args()
    if args.after:
        while (
            not STOP.exists()
            and subprocess.run(
                ["tmux", "has-session", "-t", args.after],
                check=False,
                capture_output=True,
            ).returncode
            == 0
        ):
            time.sleep(20)
    if STOP.exists():
        return
    for seed in exp.SEEDS[1:]:
        assert (exp.folder(seed, 128, "v2048") / "evaluation.json").is_file(), (
            "Main queue incomplete"
        )
        # Confirm the early 64 + 256 vs 128 result independently of the pilot comparison.
        run(seed, ["64.v256", "32.v512"])
    follow = exp.ROOT / "followup.json"
    while not STOP.exists():
        requests = exp.read(follow)
        jobs = []
        for r in requests:
            m, k = r["job"].split(".")
            assert int(m) in exp.GOLD[:-1] and k in (
                "v128",
                "v384",
                "v768",
                "v1536",
            )
            if not (exp.folder(73, int(m), k) / "evaluation.json").exists():
                jobs.append(r["job"])
        if not jobs:
            break
        run(73, sorted(jobs, key=lambda j: int(j.split(".v")[1])))
    print(
        time.ctime(),
        "Follow-up queue drained. Rebuild after adjudicating new outputs.",
        flush=True,
    )


if __name__ == "__main__":
    main()
