"""
Evaluate a model (base or a trained LoRA adapter) on the ProverQA held-out TEST set.

Student view (NL only, no privilege). Generates FOL, runs it through fol_to_smt -> z3 -> verdict,
scores answer-match accuracy (the headline OPSD-vs-SFT-vs-DPO metric). Also reports executable
rate and per-difficulty accuracy.

Usage:
  python eval.py --adapter checkpoints/opsd --tag opsd
  python eval.py --tag base                      # base model, no adapter
"""
import argparse, json, os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import accept
from train_common import SYSTEM, user_msg   # identical student prompt as training
import collections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--adapter", default=None, help="path to a trained LoRA adapter (omit for base)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-new", type=int, default=8192)    # UNIFIED gen/eval budget (matches gen.py; was 32768)
    ap.add_argument("--thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.add_argument("--wk-prompt", action="store_true",
                    help="Family/Option-A: instruct the model to ALSO emit the world-knowledge rules (∀) needed "
                         "to derive the conclusion, and keep the conclusion atomic (no inline expansion).")
    ap.add_argument("--fol-reminder", action="store_true",
                    help="Append a strong closing instruction to the USER msg forcing a final ```fol``` block "
                         "AFTER reasoning. For reasoning models (Phi-4) that emit FOL as bare prose-interleaved "
                         "lines and never re-emit a fenced block. OFF by default (Qwen/Gemma unchanged, Δ=0). "
                         "Additive to the shared SYSTEM/user_msg — does not alter the task or privileges.")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--n-samples", type=int, default=1,
                    help="samples per problem at --temperature (the ICLR protocol uses 8). Reports the MEAN "
                         "accuracy over the samples (= the 8-seed average; i.i.d. draws from the same policy) "
                         "plus the unbiased pass^4 estimator C(c,4)/C(n,4). n=1 reproduces the old behaviour.")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="tensor_parallel_size for vLLM (e.g. 2 for 32B to fit weights+KV)")
    ap.add_argument("--enforce-eager", action="store_true", default=False,
                    help="disable torch.compile/CUDA-graph capture (REQUIRED for Gemma-4: its arch graph-breaks on capture)")
    ap.add_argument("--data", default="data/proverqa_test.json", help="eval set (OOD: data/folio_val.json, data/proofwriter_val.json)")
    ap.add_argument("--shard", default="", help="data-parallel shard 'i/N': process items[i::N] and write "
                    "results/eval_<tag>.shard<i>.jsonl (rollouts only, NO summary — merge with merge_eval_shards.py). "
                    "Default off = full set + summary (unchanged).")
    args = ap.parse_args()

    items = json.load(open(args.data))
    shard_i = None
    if args.shard:
        shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        items = items[shard_i::shard_n]           # strided slice keeps difficulty balance across shards

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(args.model)
    # engine is built AFTER the prompts (below) so max_model_len is sized from the MEASURED longest prompt;
    # a static `max_new + 4096` silently eats into the completion budget on long prompts (see gen.py).
    lora_req = LoRARequest("adapter", 1, args.adapter) if args.adapter else None

    _REMINDER = ("\n\nIMPORTANT: after your reasoning, you MUST end your response with the final answer as a "
                 "fenced code block exactly in this form:\n```fol\n<one premise FOL per line>\n⊢ <conclusion FOL>\n```\n"
                 "Use the symbols ∀ ∃ ∧ ∨ ¬ → ↔ ⊕ (not words like 'and'/'or'). Output the ```fol``` block last.")
    _WK = ("\n\nThe premises may not state every general rule needed. In your ```fol``` block, ALSO include, as "
           "explicit universally-quantified formulas (∀), any general background rules required so that the "
           "conclusion can be logically DERIVED from the premises by a solver (e.g. definitions relating the "
           "predicates you used). Put these rule formulas among the premise lines, then the `⊢ conclusion`. "
           "The conclusion must be the single atomic claim from the STATEMENT (do not pre-expand it into its definition).")
    _tail = (_REMINDER if args.fol_reminder else "") + (_WK if args.wk_prompt else "")
    # OPSD-paper-style eval prompt (env-gated; default OFF = canonical). Single-message, no system turn —
    # MUST match the student/eval prompt the OPSD-style run trained on.
    KK = os.environ.get("KK_TASK") == "1"
    if KK:
        import kk_task as _KK
        # user-only (NO system turn) to MATCH the training collator (which builds [{"role":"user"}] only).
        # The KK puzzle is self-contained (task+rules+format instruction inline), so no system msg needed.
        chats = [[{"role": "user", "content": _KK.student_text(it["ctx"])}] for it in items]
    elif os.environ.get("DIRECTQA") == "1":
        import directqa as _DQ                  # direct-QA: user-only, verdict task (matches training collator)
        chats = [[{"role": "user", "content": _DQ.student_text(it["ctx"], it["q"])}] for it in items]
    elif os.environ.get("OPSD_PROMPT_STYLE") == "opsd":
        import prompts_opsd_style as _PS
        chats = [[{"role": "user", "content": _PS.user_base(it["ctx"], it["q"]) + _tail}] for it in items]
    else:
        chats = [[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": user_msg(it["ctx"], it["q"]) + _tail}] for it in items]
    # Mistral: feed token-ids (tokenize=False->string->vLLM re-tokenize mis-encodes [SYSTEM_PROMPT]/[INST]
    # as literal text). Gated on model name so the Qwen path is byte-identical. See gen.py.
    _MISTRAL = any(k in args.model.lower() for k in ("ministral", "mistral"))
    if _MISTRAL:
        def _mistral_ids(c):
            r = tok.apply_chat_template(c, tokenize=True, add_generation_prompt=True)
            if not isinstance(r, list):
                r = r["input_ids"]
            if r and isinstance(r[0], list):
                r = r[0]
            return list(r)
        prompt_ids = [_mistral_ids(c) for c in chats]
        prompts = None
        _plens = [len(x) for x in prompt_ids]
    else:
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=args.thinking) for c in chats]
        # ---- size the KV window to the MEASURED prompts so --max-new is honoured for EVERY row ----
        _plens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    _need = max(_plens) + args.max_new + 64                 # +64 slack for template/BOS accounting
    from transformers import AutoConfig
    _window = getattr(AutoConfig.from_pretrained(args.model), "max_position_embeddings", None) or _need
    assert _need <= _window, (f"prompt({max(_plens)}) + max_new({args.max_new}) = {_need} exceeds the model's "
                              f"context window ({_window}); refusing to run (vLLM would truncate silently).")
    print(f"[budget] longest prompt {max(_plens)} tok | max_new {args.max_new} | max_model_len {_need}")

    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_mem, seed=args.seed,
              max_model_len=_need, enable_lora=args.adapter is not None, max_lora_rank=64,
              tensor_parallel_size=args.tp, disable_custom_all_reduce=(args.tp > 1),
              enforce_eager=args.enforce_eager)
    # temperature==0 => greedy (deterministic); top_p must be 1.0 so it doesn't interact
    sp = SamplingParams(n=args.n_samples, temperature=args.temperature,
                        top_p=(1.0 if args.temperature == 0 else 0.9), max_tokens=args.max_new)
    if _MISTRAL:
        from vllm import TokensPrompt
        _inputs = [TokensPrompt(prompt_token_ids=x) for x in prompt_ids]
    else:
        _inputs = prompts
    outs = llm.generate(_inputs, sp, lora_request=lora_req) if lora_req else llm.generate(_inputs, sp)

    S = args.n_samples
    n = len(items); correct = executable = 0
    by_diff = collections.Counter(); corr_by_diff = collections.Counter()
    per_sample_correct = [0] * S                            # accuracy of each individual sample index
    per_item_correct = []                                   # c_i = #correct of the S samples, per problem
    first4 = []                                             # literal pass^4 on samples 0..3
    comm_tot = comm_corr = 0                                # committal subset (gold_answer != "Unknown")
    os.makedirs("results", exist_ok=True)
    _outfn = f"results/eval_{args.tag}.shard{shard_i}.jsonl" if args.shard else f"results/eval_{args.tag}.jsonl"
    with open(_outfn, "w") as f:
        _accept = (__import__("kk_task").accept if KK else (__import__("directqa").accept if os.environ.get("DIRECTQA") == "1" else accept))
        for it, o in zip(items, outs):
            assert len(o.outputs) == S, f"vLLM returned {len(o.outputs)} samples, expected {S}"
            c_i = 0; oks = []
            for si, samp in enumerate(o.outputs):
                text = samp.text
                a = _accept(text, it["gold_answer"], it["ctx"])
                ok = int(a["answer_correct"])
                executable += int(a["executable"]); correct += ok
                per_sample_correct[si] += ok; c_i += ok; oks.append(ok)
                by_diff[it["difficulty"]] += 1
                corr_by_diff[it["difficulty"]] += ok
                if it["gold_answer"] != "Unknown":
                    comm_tot += 1; comm_corr += ok
                f.write(json.dumps({"id": it["id"], "sample": si, "difficulty": it["difficulty"],
                                    "gold_answer": it["gold_answer"], "pred": a["pred"],
                                    "answer_correct": a["answer_correct"], "label": a["label"],
                                    "full_text": text}) + "\n")
            per_item_correct.append(c_i)
            # literal pass^4: 1 iff the FIRST 4 passes are all correct (the spec'd single-shot form);
            # pass4 below is the lower-variance unbiased estimator over all S samples.
            first4.append(int(all(oks[:4])) if S >= 4 else 0)

    if args.shard:                                          # sharded: rollouts only; merge_eval_shards.py builds the summary
        print(f"[shard {args.shard}] wrote {n*S} rows ({n} problems x {S}) -> {_outfn}")
        return

    N = n * S                                               # total (problem, sample) pairs
    mean_acc = correct / N
    # unbiased pass^4: P(4 i.i.d. draws all correct) = C(c_i,4)/C(S,4), averaged over problems.
    pass4 = None
    if S >= 4:
        from math import comb
        pass4 = sum(comb(c, 4) for c in per_item_correct) / (len(per_item_correct) * comb(S, 4))
    summary = {"tag": args.tag, "model": args.model, "adapter": args.adapter, "data": args.data,
               "n_problems": n, "n_samples": S, "temperature": args.temperature, "max_new": args.max_new,
               "answer_correct_mean": mean_acc, "executable_rate": executable / N,
               "per_sample_acc": [c / n for c in per_sample_correct],
               "pass4": pass4, "pass4_note": "unbiased C(c,4)/C(n_samples,4); needs n_samples>=4",
               "pass4_first4": (sum(first4) / len(first4) if S >= 4 else None),
               "committal_n": comm_tot, "committal_acc": (comm_corr / comm_tot if comm_tot else None),
               "by_difficulty": {d: {"n": by_diff[d], "acc": corr_by_diff[d] / by_diff[d]}
                                 for d in by_diff}}
    json.dump(summary, open(f"results/eval_{args.tag}.json", "w"), indent=2)

    print(f"\n=== EVAL [{args.tag}] on {n} test problems x {S} sample(s) @ T={args.temperature} ===")
    print(f"  answer-correct: {correct}/{N} = {mean_acc:.1%}   (mean over {S} samples)")
    if S > 1:
        print(f"  per-sample:     {', '.join(f'{c/n:.1%}' for c in per_sample_correct)}")
    if pass4 is not None:
        print(f"  pass^4:         {pass4:.1%}   (unbiased over {S} samples)   "
              f"| first-4: {sum(first4)/len(first4):.1%}")
    print(f"  executable:     {executable}/{N} = {executable/N:.1%}")
    if comm_tot:
        print(f"  committal:      {comm_corr}/{comm_tot} = {comm_corr/comm_tot:.1%}  (gold != Unknown)")
    for d in ["easy", "medium", "hard"]:
        if by_diff[d]:
            print(f"  {d:<7}: {corr_by_diff[d]}/{by_diff[d]} = {corr_by_diff[d]/by_diff[d]:.1%}")
    print(f"  summary -> results/eval_{args.tag}.json")


if __name__ == "__main__":
    main()
