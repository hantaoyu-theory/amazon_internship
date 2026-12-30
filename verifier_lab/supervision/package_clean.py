"""Local archive of the cleaned data, reader, verification code, and frozen IDs."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import clean_names


def build():
    root = clean_names.CLEAN
    info = clean_names.verify()
    archive = Path("data/autoformalization-clean-names.zip")
    tmp = archive.with_suffix(".tmp")
    files = [
        "__init__.py",
        "clean_names.py",
        "naming.py",
        "benchmark.py",
        "binary_reward.py",
        "equivalence.py",
        "fidelity.py",
        "solver.py",
        "test_ids.json",
    ]
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name in [*info["sha256"], "manifest.json"]:
            z.write(root / name)
        for name in files:
            z.write(Path("supervision") / name)
        z.write("supervision/CLEAN.md", "README.md")
        z.write("data/supervision/manifest.json", "original_manifest.json")
        z.write("runs/clean192/s73/design.json", "design.json")
        requirements = Path("requirements.txt").read_text().splitlines()
        z.writestr(
            "requirements.txt",
            "".join(
                x + "\n"
                for x in requirements
                if x.startswith(("z3-solver", "python-sat"))
            ),
        )
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for name, expected in info["sha256"].items():
            assert hashlib.sha256(z.read(str(root / name))).hexdigest() == expected
        assert len(json.loads(z.read("design.json"))["training"]["ids"]) == 192
    tmp.replace(archive)
    digest = clean_names.digest(archive)
    archive.with_suffix(".zip.sha256").write_text(digest + "  " + archive.name + "\n")
    print(archive, archive.stat().st_size, digest)


if __name__ == "__main__":
    build()
