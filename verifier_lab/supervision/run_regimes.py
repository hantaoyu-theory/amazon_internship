"""Sequential dev-only runs. Use --queue for this VM's launch deadline."""

import argparse
import datetime as dt
import fcntl
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .regimes import ORDER, path, report, work


@contextmanager
def exclusive(seed, queue, latest_start=None):
    directory = work(seed)
    directory.mkdir(exist_ok=True, parents=True)
    if latest_start is not None and (not queue or latest_start.tzinfo is None):
        raise ValueError("A custom cutoff requires --queue and an explicit UTC offset")
    end = (
        latest_start or dt.datetime.fromisoformat("2026-12-26T19:00:00-05:00")
    ).timestamp()

    def check():
        if Path("STOP").exists() or (queue and time.time() >= end):
            print("Stopping between jobs", flush=True)
            sys.exit(0)

    def invoke(*args):
        while True:
            check()
            active = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-compute-apps=pid",
                    "--format=csv,noheader",
                ],
                text=True,
            )
            if not active.strip():
                break
            time.sleep(10)
        print(dt.datetime.now(), args, flush=True)
        subprocess.run(
            [sys.executable, "-m", *map(str, args), "--seed", str(seed)], check=True
        )

    with (directory.parent / "regimes.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not queue:
                    raise
                check()
                print(
                    "Waiting for the current single-GPU run to release its lock",
                    flush=True,
                )
                time.sleep(30)
        check()
        yield check, invoke


def run(seed, budgets, queue, latest_start=None):
    directory = work(seed)
    with exclusive(seed, queue, latest_start) as (check, invoke):
        completed = directory / "finished.json"
        if completed.exists():
            prior = json.loads(completed.read_text())
            if prior["budgets"] != budgets:
                previous = "-".join(map(str, prior["budgets"]))
                completed.replace(directory / f"finished-{previous}.json")
        report(seed, budgets)
        for n in budgets:
            for arm in ORDER:
                check()
                root = path(seed, n, arm)
                if not (root / "recipe.json").exists():
                    invoke("supervision.regimes", "train", arm, n)
                if not (root / "dev.metrics.json").exists():
                    invoke("supervision.regimes", "score", arm, n)
                report(seed, budgets)
        (directory / "finished.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "budgets": budgets,
                    "methods": list(ORDER),
                    "finished": time.time(),
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", action="store_true")
    parser.add_argument("--latest-start", type=dt.datetime.fromisoformat)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--budgets", type=int, nargs="+", default=[16, 64])
    args = parser.parse_args()
    print(dt.datetime.now(), "Starting worker for", args, flush=True)
    run(args.seed, args.budgets, args.queue, args.latest_start)
