"""Run one matched development pilot. Wait for a free GPU between stages."""

import argparse
import datetime as dt
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("runs/fol/s73")
ORDER = ("warm", "sft", "grpo", "opd", "opd_verdict", "opd_gold")


def folder(mode):
    return ROOT / ("warm" if mode == "warm" else mode + "16")


def report():
    rows = []
    ids = None
    warm = set()
    for mode in ORDER:
        folder_path = folder(mode)
        path = folder_path / "dev.metrics.json"
        if not path.exists():
            continue
        recipe = json.loads((folder_path / "recipe.json").read_text())
        if mode == "warm":
            warm = set(recipe["ids"])
        else:
            if ids is None:
                ids = recipe["ids"]
            assert ids == recipe["ids"] and not warm.intersection(ids)
        log = [
            json.loads(s)
            for s in (folder_path / "train.jsonl").read_text().splitlines()
        ]
        row = {
            "mode": mode,
            "training_wall_s": log[-1]["seconds"],
            "unique_prompts": len(recipe["ids"]),
            "fol_labels": 48 if mode in ("sft", "opd_gold", "warm") else 0,
            "verdict_labels": 48 if mode in ("grpo", "opd_verdict") else 0,
        }
        for key in (
            "teacher_tokens",
            "rollout_tokens",
            "tokens",
            "updates",
            "variable_groups",
        ):
            row[key] = sum(s.get(key, 0) for s in log)
        rows.append(dict(**row, dev=json.loads(path.read_text())))
    out = ROOT / "summary.json"
    out.with_suffix(".tmp").write_text(json.dumps(rows, indent=2))
    out.with_suffix(".tmp").replace(out)
    print(
        "Completed dev evaluations",
        [(r["mode"], round(100 * r["dev"]["macro_accuracy"], 1)) for r in rows],
        flush=True,
    )


def run(queue):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = dt.datetime.fromisoformat("2026-12-26T19:00:00-05:00").timestamp()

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
                ).strip()
                if not active:
                    break
                time.sleep(20)
            print(dt.datetime.now(), args, flush=True)
            subprocess.run(
                [sys.executable, "-m", "supervision.train", *args], check=True
            )

        for mode in ORDER:
            path = folder(mode)
            if not (path / "recipe.json").exists():
                invoke(mode)
            if not (path / "dev.metrics.json").exists():
                invoke(mode, "--evaluate", "dev")
            report()
        (ROOT / "finished").write_text(str(time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--queue", action="store_true", help="Apply the local launch cutoff"
    )
    run(parser.parse_args().queue)
