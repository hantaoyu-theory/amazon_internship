"""Inference-only replay for clean192. Never load labels or update model weights via an optimizer.

Reconstruct both saved BF16 endpoints by direct matrix addition. Compare to
the project loader tensor by tensor. Also evaluate the actual training policy
that has only the shared prefix merged and has its last LoRA adapter active.
"""

import copy
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate import load

from .benchmark import format_prompt

ROOT = Path("runs/clean192/s73")
OUT = ROOT / "verification"
BASE = "models/Qwen3-1.7B"
ARMS = ("continued_sft", "binary_grpo")


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def data():
    design = read(ROOT / "design.json")
    ids = design["dev_ids"]
    assert len(set(ids)) == len(ids) == 96
    assert not set(ids).intersection(design["training"]["ids"])
    prompts = {}
    for ds in ("proverqa", "proofwriter", "prontoqa"):
        path = Path("data/supervision_baseverb_v2") / ds / "dev/prompts.jsonl"
        for row in map(json.loads, path.read_text().splitlines()):
            if row["id"] in ids:
                assert row["id"] not in prompts
                assert set(row) == {"id", "world", "statement", "context"}
                row.update(layout="schema", dataset=ds)
                prompts[row["id"]] = row
    return sorted([prompts[uid] for uid in ids], key=lambda r: len(r["context"]))


def merge(m, name):
    config = read(ROOT / name / "adapter_config.json")
    assert config["peft_type"] == "LORA" and not config["fan_in_fan_out"]
    path = ROOT / name / "adapter_model.safetensors"
    tensors = load_file(path, device="cuda:0")
    scale = config["lora_alpha"] / config["r"]
    layers = 0
    counts = torch.zeros(5, device="cuda", dtype=torch.float64)
    for module, param in m.named_parameters():
        key = "base_model.model." + module.removesuffix(".weight")
        if key + ".lora_A.weight" not in tensors:
            continue
        a = tensors.pop(key + ".lora_A.weight")
        b = tensors.pop(key + ".lora_B.weight")
        assert param.dtype == torch.bfloat16 and a.dtype == b.dtype == torch.float32
        delta = (b @ a) * scale
        before = param.float()
        param.add_(delta)
        applied = param.float() - before
        counts += torch.stack(
            [
                delta.square().sum(),
                applied.square().sum(),
                (delta * applied).sum(),
                applied.count_nonzero(),
                delta.new_tensor(delta.numel()),
            ]
        ).double()
        layers += 1
    assert not tensors and layers == 196
    d2, a2, inner, changed, total = counts.tolist()
    return {
        "sha256": sha(path),
        "layers": layers,
        "total": int(total),
        "changed": int(changed),
        "changed_fraction": changed / total,
        "delta_norm": math.sqrt(d2),
        "applied_norm": math.sqrt(a2),
        "norm_ratio": math.sqrt(a2 / d2),
        "cosine": inner / math.sqrt(a2 * d2),
    }


def match_official(m, name):
    orig, _ = load(BASE, str(ROOT / name))
    expected = dict(orig.named_parameters())
    checks = 0
    for k, p in m.named_parameters():
        other = expected.pop(k)
        assert p.dtype == other.dtype and torch.equal(p, other), k
        checks += 1
    assert not expected
    return checks


def active(prefix, name):
    net = PeftModel.from_pretrained(copy.deepcopy(prefix), str(ROOT / name)).eval()
    saved = load_file(ROOT / name / "adapter_model.safetensors", device="cuda:0")
    for k, p in net.named_parameters():
        if ".lora_" in k:
            x = saved.pop(k.replace(".default.", "."))
            assert p.dtype == x.dtype == torch.float32 and torch.equal(p, x), k
    assert not saved and net.active_adapters == ["default"]
    layers = [l for l in net.modules() if hasattr(l, "lora_A")]
    assert len(layers) == 196 and all(
        not l.merged and not l.disable_adapters for l in layers
    )
    return net


def decode(net, tok, rows, name, *, destination=None):
    output = []
    net.eval()
    stops = net.generation_config.eos_token_id
    for off in range(0, len(rows), 32):
        batch = rows[off : off + 32]
        chats = [format_prompt(x["dataset"], x) for x in batch]
        inputs = tok.apply_chat_template(
            chats,
            tokenize=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
            add_generation_prompt=True,
            enable_thinking=False,
        ).to("cuda")
        length = inputs["input_ids"].shape[1]
        out = net.generate(
            **inputs,
            do_sample=False,
            temperature=1.0,
            top_k=50,
            top_p=1.0,
            max_new_tokens=768,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        for row, tokens in zip(batch, out[:, length:].tolist(), strict=True):
            n = next((j + 1 for j, z in enumerate(tokens) if z in stops), len(tokens))
            output.append(
                {
                    "id": row["id"],
                    "tokens": n,
                    "text": tok.decode(tokens[:n], skip_special_tokens=True),
                }
            )
        print(name, len(output), flush=True)
    path = destination or OUT / (name + ".jsonl")
    tmp = path.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in output))
    tmp.replace(path)
    return output


def same(xs, ys):
    assert len(xs) == len(ys) == 96
    assert [x["id"] for x in xs] == [x["id"] for x in ys]
    return sum(
        x["text"] == y["text"] and x["tokens"] == y["tokens"]
        for x, y in zip(xs, ys, strict=True)
    )


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = data()
    prefix = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    ).eval()
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    stats = {"initial": merge(prefix, "initial")}
    stats["initial"]["identical_loader_tensors"] = match_official(prefix, "initial")
    results = {}
    for name in ARMS:
        m = copy.deepcopy(prefix)
        stats[name] = merge(m, name)
        stats[name]["identical_loader_tensors"] = match_official(m, name)
        print(name, stats[name], flush=True)
        saved = [
            json.loads(x) for x in (ROOT / name / "dev.jsonl").read_text().splitlines()
        ]
        regenerated = decode(m, tok, rows, name + "_merged")
        results[name + "_merged"] = regenerated
        stats[name]["replayed_text_and_length"] = same(saved, regenerated)
        print(
            "Identical to saved",
            name,
            stats[name]["replayed_text_and_length"],
            flush=True,
        )
        del m
        gc.collect()
    results["initial"] = decode(prefix, tok, rows, "initial")
    for name in ARMS:
        m = active(prefix, name)
        results[name + "_active"] = decode(m, tok, rows, name + "_active")
        del m
        gc.collect()
    stats["identical_text_and_length"] = {
        k: {j: same(a, b) for j, b in results.items()} for k, a in results.items()
    }
    stats["output_sha256"] = {k: sha(OUT / (k + ".jsonl")) for k in results}
    (OUT / "weights.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
