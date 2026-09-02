"""Merge a LoRA adapter into its base model and save the full model — needed because vllm 0.19 does not
support serving LoRA on Gemma4ForConditionalGeneration ('does not support LoRA yet'). We merge, then eval
the merged full model as a plain model (no vLLM LoRA path). Text-tower LoRA only (regex-targeted), so the
merge is clean. Usage: python merge_lora.py --base google/gemma-4-E4B-it --adapter <ckpt> --out <dir>"""
import argparse, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

print(f"[merge] loading base {args.base}")
base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
print(f"[merge] applying adapter {args.adapter}")
model = PeftModel.from_pretrained(base, args.adapter)
print("[merge] merge_and_unload")
model = model.merge_and_unload()
model.save_pretrained(args.out, safe_serialization=True)
AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)

# BACKFILL missing base tensors: Gemma-4's HF weight file has k_norm for ALL layers, but the model's
# Python class only instantiates k_norm on non-KV-shared layers, so merge_and_unload().state_dict()
# DROPS k_norm for the 18 shared layers (24-41). vLLM builds k_norm for all layers and errors on the
# missing ones. Copy any base tensors absent from the merged save directly from the base file.
print("[merge] backfilling base tensors dropped by merge (e.g. shared-layer k_norm)")
import glob, json as _json
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from huggingface_hub import hf_hub_download

# Resolve base weight shards: single-file (E2B/E4B: model.safetensors) OR sharded (31B: index + shards).
def _base_shards(repo):
    try:
        f = hf_hub_download(repo, "model.safetensors")   # single-file case (small rungs)
        return [f]
    except Exception:
        idx = hf_hub_download(repo, "model.safetensors.index.json")   # sharded case (31B)
        shard_names = sorted(set(_json.load(open(idx))["weight_map"].values()))
        return [hf_hub_download(repo, s) for s in shard_names]

base_files = _base_shards(args.base)
# map each base key -> the shard file that holds it (so we open only the needed shard per missing tensor)
base_key_to_file = {}
for bf in base_files:
    with safe_open(bf, "pt") as bw:
        for k in bw.keys():
            base_key_to_file[k] = bf
base_keys = set(base_key_to_file)
merged_files = sorted(glob.glob(os.path.join(args.out, "*.safetensors")))
merged_keys = set()
for mf in merged_files:
    with safe_open(mf, "pt") as mw:
        merged_keys |= set(mw.keys())
missing = sorted(base_keys - merged_keys)
print(f"[merge] base shards={len(base_files)} merged shards={len(merged_files)} | {len(missing)} base tensors missing (backfilling): {missing[:3]}{'...' if len(missing)>3 else ''}")
if missing:
    # backfill each missing tensor into the FIRST merged shard (small: k_norm etc.; keeps it simple + valid).
    target = merged_files[0]
    sd = load_file(target)
    # group missing keys by source shard to minimize open() calls
    from collections import defaultdict as _dd
    by_shard = _dd(list)
    for k in missing: by_shard[base_key_to_file[k]].append(k)
    for bf, keys in by_shard.items():
        with safe_open(bf, "pt") as bw:
            for k in keys: sd[k] = bw.get_tensor(k)
    save_file(sd, target, metadata={"format": "pt"})
    print(f"[merge] backfilled {len(missing)} tensors -> {os.path.basename(target)} now has {len(sd)} tensors")
# gemma4 is multimodal — vLLM wants the processor/preprocessor_config too, even for text-only use.
try:
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    print("[merge] saved processor (preprocessor_config.json)")
except Exception as e:
    print(f"[merge] AutoProcessor save skipped ({type(e).__name__}); copying config files instead")
    import glob, shutil, os
    from huggingface_hub import snapshot_download
    src = snapshot_download(args.base, allow_patterns=["*preprocessor*", "*processor*", "*.json"])
    for f in glob.glob(os.path.join(src, "*preprocessor*")) + glob.glob(os.path.join(src, "*processor_config*")):
        shutil.copy(f, args.out)
print(f"[merge] saved merged model -> {args.out}")
print("MERGE_DONE")
