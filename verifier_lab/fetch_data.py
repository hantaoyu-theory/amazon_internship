import argparse
import concurrent.futures
import hashlib
import json
import pathlib

import requests


def ds(folder, repo, prefix):
    root = pathlib.Path("data", folder)
    root.mkdir(exist_ok=True, parents=True)
    m = requests.get(
        "https://huggingface.co/api/datasets/"
        + repo
        + "/revision/"
        + json.loads(pathlib.Path("revisions.json").read_text())[repo]
        + "?blobs=true",
        timeout=60,
    ).json()
    (root / "info.json").write_text(json.dumps(m))
    for i in m["siblings"]:
        name = i["rfilename"]
        if not name.startswith(prefix):
            continue
        p = root / name.split("/")[-1]
        if p.exists() and p.stat().st_size == i["size"]:
            continue
        r = requests.get(
            f"https://huggingface.co/datasets/{repo}/resolve/{m['sha']}/{name}",
            timeout=90,
        )
        r.raise_for_status()
        assert len(r.content) == i["size"]
        if i.get("lfs"):
            assert hashlib.sha256(r.content).hexdigest() == i["lfs"]["sha256"]
        p.write_bytes(r.content)
        print(p, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--legacy", action="store_true", help="Include historical study sources"
    )
    args = parser.parse_args()
    sources = [
        ("pw", "hitachi-nlp/proofwriter_processed_OWA", "depth-5/"),
        ("pt", "extraordinarylab/pronto-qa", "data/"),
        ("pq", "opendatalab/ProverQA", "dev/"),
    ]
    if args.legacy:
        sources.extend(
            [
                ("nl", "hitachi-nlp/proofwriter_processed_OWA", "NatLang/"),
                ("pw2", "tasksource/proofwriter", "data/"),
            ]
        )
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        tasks = [ex.submit(ds, *args) for args in sources]
        for t in tasks:
            t.result()
