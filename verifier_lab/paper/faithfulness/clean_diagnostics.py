"""Audit how the fixed normalization changes binary labels on saved text."""

import argparse
import json
from collections import Counter, defaultdict

from supervision import binary_grpo as prior
from supervision import binary_reward, clean_names, clean_run, compute, naming
from supervision.benchmark import SETS

from .binary_diagnostics import diagnose


def inventory(ids):
    result = {}
    for ds in SETS:
        result[ds] = {}
        for label, bank in [
            ("original", clean_names.SOURCE),
            ("clean", clean_names.CLEAN),
        ]:
            all_names, selected, seen = set(), set(), set()
            for split in clean_names.SPLITS:
                with (bank / ds / split / "fol.jsonl").open() as f:
                    for item in map(json.loads, f):
                        uid = item["id"]
                        assert uid not in seen
                        seen.add(uid)
                        names = naming.symbols([*item["premises"], item["conclusion"]])
                        all_names.update(names)
                        if uid in ids:
                            selected.update(names)
            assert len(seen & set(ids)) == clean_run.N
            result[ds][label] = {
                "questions": len(seen),
                "vocabulary": len(all_names),
                "pairs": clean_names.pairs(all_names),
                "selected_names": len(selected),
                "selected_pairs": clean_names.pairs(selected),
            }
    return result


def compare(samples, original, refs):
    cleaned = []
    transitions = Counter()
    before = defaultdict(list)
    after = defaultdict(list)
    ids = set()
    for x in samples:
        k = x["id"]
        ids.add(k)
        ds = k.split(":")[0]
        raw = x["text"]
        text = naming.clean_text(ds, raw)
        orig_score, _ = binary_reward.check(ds, original[k], raw)
        score, reason = binary_reward.check(ds, refs[k], text)
        assert orig_score == x["reward"]
        transitions[f"{orig_score}_to_{score}"] += 1
        before[x["step"], k].append(orig_score)
        after[x["step"], k].append(score)
        cleaned.append(dict(x, text=text, reward=score, reason=reason))
    assert len(ids) == 192
    out = diagnose(cleaned, refs)
    group_changes = Counter()
    for k, g in before.items():
        a = "mixed" if len(set(g)) == 2 else "uniform"
        b = "mixed" if len(set(after[k])) == 2 else "uniform"
        group_changes[a + "_to_" + b] += 1
    out.update(old_to_cleaned=transitions, group_changes=group_changes)
    return out


def current(samples, refs):
    cleaned = []
    count = Counter()
    for x in samples:
        k = x["id"]
        ds = k.split(":")[0]
        raw = x["text"]
        text = naming.clean_text(ds, raw)
        r, _ = binary_reward.check(ds, refs[k], text)
        assert r == x["reward"]
        raw_score, _ = binary_reward.check(ds, refs[k], raw)
        count["accepted_only_after_normalization"] += int(r == 1 and raw_score == 0)
        count["changed_text"] += int(raw != text)
        count["raw_exact"] += int(raw == refs[k])
        cleaned.append(dict(x, text=text))
    report = diagnose(cleaned, refs)
    report["raw"] = count
    report["by_dataset"] = {
        ds: diagnose([x for x in cleaned if x["id"].startswith(ds + ":")], refs)[
            "summary"
        ]
        for ds in SETS
    }
    # Distinguish prompt visits from distinct labels that contributed a
    # nonzero group-relative advantage after the three shared SFT epochs.
    groups = defaultdict(list)
    for x in cleaned:
        groups[x["step"], x["id"]].append(x["reward"])
    for ds, counts in [*report["by_dataset"].items(), ("all", report["summary"])]:
        selected = [
            (k, sum(scores))
            for (_, k), scores in groups.items()
            if ds == "all" or k.startswith(ds + ":")
        ]
        counts["unique_questions"] = len({k for k, _ in selected})
        counts["unique_mixed_questions"] = len({k for k, n in selected if 0 < n < 4})
        counts["all_pass"] = sum(n == 4 for _, n in selected)
        counts["all_fail"] = sum(n == 0 for _, n in selected)
        assert (
            counts["groups"]
            == counts["all_pass"] + counts["all_fail"] + counts["mixed"]
        )
    return report


def main(archive):
    _, refs, _ = clean_run.inputs()
    path = clean_run.ROOT
    if archive:
        _, old, _ = prior.inputs()
        compute.save(path / "lexicon.json", inventory(refs))
        samples = prior.lines(prior.MODEL / "samples.jsonl")
        result = compare(samples, old, refs)
        compute.save(path / "old_rescored.json", result)
    else:
        audit = prior.read(clean_run.MODEL / "audit.json")
        result = current(prior.lines(clean_run.MODEL / "samples.jsonl"), refs)
        assert audit["mixed"] == result["summary"]["mixed"]
        compute.save(path / "diagnostics.json", result)
    print({k: v for k, v in result.items() if k != "details"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    main(parser.parse_args().archive)
