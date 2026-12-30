"""Make a portable, checksum-tested local copy of the supervision bank."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .benchmark import ROOT, SETS


def build():
    metadata = Path(__file__).parent
    manifest = json.loads((ROOT / "manifest.json").read_text())
    audit = json.loads((metadata / "audit.json").read_text())
    assert set(audit["verified"]) == set(SETS)
    assert set(manifest["stats"]) == {
        f"{ds}/{sp}" for ds in SETS for sp in ("train", "dev", "test")
    }
    assert audit["total"] == manifest["questions"]
    dest = ROOT.parent / "autoformalization-labels.zip"
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name in [*manifest["sha256"], "manifest.json"]:
            z.write(ROOT / name, ROOT / name)
        for name in [
            "README.md",
            "test_ids.json",
            "audit.json",
            "calibration.json",
            "proverqa_aliases.tsv",
        ]:
            z.write(metadata / name, "supervision/" + name)
        for src in sorted(metadata.glob("*.py")):
            z.write(src, "supervision/" + src.name)
        z.write(metadata / "README.md", "README.md")
        for name in [
            "requirements.txt",
            "revisions.json",
            "fetch_model.py",
            "fetch_data.py",
            "generate.py",
            "logic.py",
            "archive/opsd_autoformal/core/fol_to_smt.py",
        ]:
            z.write(name, name)
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for name, sha in manifest["sha256"].items():
            assert hashlib.sha256(z.read(str(ROOT / name))).hexdigest() == sha
        print(
            len(z.namelist()),
            "entries, verified",
            len(manifest["sha256"]),
            "JSONL files",
        )
    tmp.replace(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_text(digest + "  " + dest.name + "\n")
    print(dest, dest.stat().st_size, digest)


if __name__ == "__main__":
    build()
