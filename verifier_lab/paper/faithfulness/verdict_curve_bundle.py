"""Build a portable, self-contained reader and supporting data after final scoring."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .verdict_curve import ROOT, checks, exp

ARCHIVE = ROOT.parent / "proverqa-study.zip"


def package():
    assert exp.read(ROOT / "pending.json") == []
    jobs = exp.read(ROOT / "finished.json")["jobs"]
    assert jobs == exp.read(ROOT / "design.json")["jobs"]
    scores = checks.sheet(ROOT / "summary.csv")
    assert len(scores) == 11 and all(x["unread"] == "0" for x in scores)
    training = checks.sheet(ROOT / "training.csv")
    assert sum(int(x["rollouts"]) for x in training) == 10880
    html = (ROOT / "review.html").read_text()
    data = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert len(data["questions"]) == 150
    assert all(len(row["outputs"]) == 11 for row in data["questions"])
    assert len(checks.sheet(ROOT / "translations.csv")) == 1650
    assert len(checks.sheet(ROOT / "groups.csv")) == 2720
    files = {
        name: (ROOT / name).read_bytes()
        for name in (
            "curves.png",
            "curves.pdf",
            "PROGRESS.md",
            "design.json",
            "finished.json",
            "summary.csv",
            "pairs.csv",
            "crossings.csv",
            "slices.csv",
            "outcomes.csv",
            "scope.csv",
            "scope_examples.csv",
            "translations.csv",
            "groups.csv",
            "training.csv",
            "review.html",
        )
    }
    files["README.txt"] = (
        b"Extract the entire folder and open review.html in a browser. All questions, "
        b"outputs and judgments are embedded in the page. PROGRESS.md and curves.pdf "
        b"show the main comparisons. Read study.md for methods and limitations. "
        b"The notes retain links into the original research workspace.\n\n"
        b"Each of the eight GRPO runs has its own folder with the initial adapter digest, "
        b"training recipe, samples, batch logs and greedy generations. The source answer "
        b"for each training question is in groups.csv. In a given run, join by question ID. "
        b"The reward for an individual generation is one when prediction equals label. "
        b"The answers for development questions, including those for the three SFT-only "
        b"baselines, are in translations.csv. Ratings come from AI review. These results "
        b"use one training seed and 150 development questions. The model weights and "
        b"training corpus remain in the original research workspace.\n"
    )
    files["study.md"] = (
        Path("paper/faithfulness/VERDICT_CURVE.md")
        .read_text()
        .replace("../../runs/verdict_curve/s73/", "")
        .replace("../VERDICT_LITERATURE.md", "VERDICT_LITERATURE.md")
        .encode()
    )
    for item in (
        "VERDICT_LITERATURE.md",
        "literature_label_efficiency.md",
        "literature_logic.md",
        "literature_reasoning.md",
        "related_work.bib",
    ):
        files[item] = (Path("paper") / item).read_bytes()
    for n, k in jobs:
        directory = exp.dest(n, k)
        for name in (
            "evaluation.json",
            "dev.jsonl",
            "grpo/recipe.json",
            "grpo/train.jsonl",
            "grpo/samples.jsonl",
        ):
            path = directory / name
            files[str(path.relative_to(ROOT))] = path.read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(blob).hexdigest()}  {name}\n"
        for name, blob in sorted(files.items())
    ).encode()
    with ZipFile(ARCHIVE, "w") as pack:
        for name, blob in sorted(files.items()):
            pack.writestr(ZipInfo(name), blob, compress_type=ZIP_DEFLATED)
    with ZipFile(ARCHIVE) as pack:
        assert pack.testzip() is None
        assert all(pack.read(name) == blob for name, blob in files.items())
    digest = exp.sha(ARCHIVE)
    ARCHIVE.with_suffix(".zip.sha256").write_text(f"{digest}  {ARCHIVE.name}\n")
    print(ARCHIVE, ARCHIVE.stat().st_size, digest)


if __name__ == "__main__":
    package()
