"""Gemma-4 stack SMOKE TEST — the GATE before any multi-hour training on inst2.

Gemma-4 (gemma4 / gemma4_unified) is post-cutoff and needs an upgraded stack (transformers 5.x + vllm
>=0.25) in an ISOLATED venv. Because that is a major-version jump from the Qwen3 stack (transformers
4.57 / vllm 0.11 / trl 0.26 / peft 0.17), the training + inference APIs may have drifted. This script
exercises the whole chain on ONE rung so failures surface in ~2 min, not 8 h into a run.

Checks (each prints PASS/FAIL; exits nonzero on any FAIL):
  1. transformers/vllm/trl/peft import + versions; gemma4 arch registered
  2. tokenizer loads; chat template renders (system role + enable_thinking) without error
  3. FOL unicode (∀∃∧∨¬→↔⊕⊢) round-trips through the tokenizer
  4. model loads (text tower); LoRA attaches to q/k/v/o/gate/up/down; 1 forward+backward step runs
  5. vLLM generates 1 completion; verify.extract_fol pulls a FOL block; fol_to_smt->z3 returns a verdict

Usage:  python gemma4_smoke.py --model google/gemma-4-E2B-it            # HF-gated rungs need a token
        python gemma4_smoke.py --model google/gemma-4-12B-it --tp 1     # 12B public, no token needed
"""
import argparse, json, os, sys, traceback
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))

FAILS = []
def check(name, fn):
    try:
        r = fn()
        print(f"  [PASS] {name}" + (f"  -> {r}" if r else ""))
        return r
    except Exception as e:
        print(f"  [FAIL] {name}: {type(e).__name__}: {str(e)[:200]}")
        traceback.print_exc()
        FAILS.append(name)
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--tp", type=int, default=1)
    args = ap.parse_args()
    print(f"===== GEMMA-4 SMOKE TEST: {args.model} (tp={args.tp}) =====")

    # 1) stack + arch registry
    def stack():
        import transformers, vllm, trl, peft, accelerate, torch
        v = f"transformers {transformers.__version__} | vllm {vllm.__version__} | trl {trl.__version__} | peft {peft.__version__} | accelerate {accelerate.__version__} | torch {torch.__version__}"
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
        gem = [k for k in CONFIG_MAPPING_NAMES if "gemma4" in k]
        assert gem, "gemma4 arch NOT in transformers CONFIG_MAPPING_NAMES — stack too old"
        return v + f" | gemma4 types: {gem}"
    check("stack + gemma4 arch registered", stack)

    # 2) tokenizer + chat template
    from transformers import AutoTokenizer
    tok = check("tokenizer load", lambda: AutoTokenizer.from_pretrained(args.model) and "ok")
    tok = AutoTokenizer.from_pretrained(args.model)
    from train_common import SYSTEM, user_msg
    def tmpl():
        p = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": user_msg("All cats are mammals. Fluffy is a cat.", "Fluffy is a mammal.")}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        assert len(p) > 50
        return f"rendered {len(p)} chars, head={p[:60]!r}"
    check("chat template (system + enable_thinking)", tmpl)

    # 3) FOL unicode round-trip
    def uni():
        fol = "∀x (Cat(x) → Mammal(x)) ∧ ¬Dog(x) ∨ ∃y P(y) ↔ Q ⊕ R\n⊢ Mammal(Fluffy)"
        back = tok.decode(tok(fol)["input_ids"], skip_special_tokens=True)
        missing = [c for c in "∀∃∧∨¬→↔⊕⊢" if c not in back]
        assert not missing, f"glyphs dropped: {missing}"
        return "all FOL glyphs survive"
    check("FOL unicode round-trip", uni)

    # 4) model load + LoRA + 1 train step
    def train_step():
        import torch, gc
        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
        # multimodal 12B: AutoModelForCausalLM should resolve the text tower; if not, this FAILs loudly.
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
        # Gemma-4 nests the text tower under `language_model` and has a vision tower whose projections
        # are Gemma4ClippableLinear (peft can't target those) -> regex-scope LoRA to the text tower only.
        peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                              target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
        model = get_peft_model(model, peft_cfg)
        n_lora = sum(p.numel() for n,p in model.named_parameters() if p.requires_grad)
        n_vis = sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and "vision" in n)
        assert n_lora > 0, "no trainable LoRA params attached — target_modules mismatch for gemma4"
        assert n_vis == 0, f"LoRA leaked onto vision tower ({n_vis} params) — regex too broad"
        text = tok.apply_chat_template(
            [{"role":"user","content":"translate: all cats are mammals"},
             {"role":"assistant","content":"```fol\n∀x (Cat(x) → Mammal(x))\n⊢ Mammal(Fluffy)\n```"}],
            tokenize=False)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        out = model(**enc, labels=enc["input_ids"])
        out.loss.backward()
        loss = out.loss.item()
        # FREE the HF model + all activations before the vLLM check — otherwise the ~24GB (12B) / bigger
        # (31B) resident weights leave too little free VRAM and vLLM's memory-utilization check aborts
        # ("Free memory ... less than desired GPU memory utilization"). That OOM was previously misread as
        # a gemma4_unified arch failure; the arch is fine, the smoke test just didn't release the model.
        del model, out, enc
        model = None
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        return f"LoRA params={n_lora:,}; 1 fwd+bwd ok, loss={loss:.3f}"
    check("model load + LoRA attach + 1 train step", train_step)

    # 5) vLLM generate + extract + z3
    def gen_extract():
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
        from vllm import LLM, SamplingParams
        from verify import accept
        llm = LLM(model=args.model, gpu_memory_utilization=0.85, max_model_len=8192,
                  tensor_parallel_size=args.tp, disable_custom_all_reduce=(args.tp > 1),
                  enforce_eager=True)   # gemma4: torch.compile graph-capture fails on gemma4 arch
        prompt = tok.apply_chat_template(
            [{"role":"system","content":SYSTEM},
             {"role":"user","content":user_msg("All cats are mammals. Fluffy is a cat.","Fluffy is a mammal.")}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        o = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=4096))
        txt = o[0].outputs[0].text
        a = accept(txt, "True", "All cats are mammals. Fluffy is a cat.")
        return f"gen {len(txt)} chars; extract label={a['label']} pred={a['pred']} exec={a['executable']}"
    check("vLLM generate + extract_fol + z3 verdict", gen_extract)

    print("\n" + ("="*50))
    if FAILS:
        print(f"SMOKE TEST FAILED ({len(FAILS)}): {FAILS}")
        print("Do NOT launch training. Fix the stack first.")
        sys.exit(1)
    print("SMOKE TEST PASSED — stack is Gemma-4-ready. Safe to launch training.")
    print("DONE_SMOKE_OK")

if __name__ == "__main__":
    main()
