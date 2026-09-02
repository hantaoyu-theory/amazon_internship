"""
TIER 1 solver-interactive trajectory generation against a SERVED large model (e.g. Qwen3-235B-Thinking
via vLLM TP=8, OpenAI-compatible). The model writes an FOL formalization; we run it through z3
(verify.verdict_of); feed the result back as feedback; the model REPAIRS — up to K rounds, stopping
when z3's verdict matches the gold answer. full_text = the WHOLE derive->verify->repair trace.

This is a LARGE-MODEL, SIZE-INDEPENDENT teacher (like gen_frontier.py): generate ONCE, reuse the file
across all student sizes for Tier-1 SFT/DPO (imitate the trace) and OPSD --tier 1 (teacher context).

The solver loop is the teacher's strength: even a moderate model (235B ~= our 14B raw) becomes a strong
teacher because z3 catches & drives repair of its mistakes -> high Gold yield + solver-grounded reasoning.

TIER 1 proper (default): model sees ONLY NL; gold ANSWER is the z3 target to decide if repair is needed
               (NOT shown gold FOL). Genuine discovery + repair (Sequent-Prover style).
--privileged : ABLATION: model also sees the gold FOL (derive "as if unseen", repair with solver).

Backend-agnostic OpenAI client (self-hosted vLLM or API). Output schema matches gen.py + final_fol_text
+ solver_rounds, so training code consumes it unchanged.

Usage (on the box serving 235B):
  python gen_solver.py --split train --n 1200 --base-url http://localhost:8000/v1 \
    --model Qwen/Qwen3-235B-A22B-Thinking-2507 --rounds 3 --out results/traj_solver.jsonl
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import accept, verdict_of

SYSTEM = (
    "You translate a natural-language logical-reasoning problem into a first-order logic (FOL) "
    "formalization, and you VERIFY your translation with an automated solver, repairing it if the "
    "solver reveals an error.\n"
    "Think step by step about predicates, entities, quantifiers, connectives, then output ONE "
    "```fol ... ``` block: one FOL formula per premise (one per line), then a final line "
    "`⊢ <conclusion-FOL>`. Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates like likes(Alice, Bob), constants "
    "capitalized. Do NOT state whether the statement is true — the solver decides. Translate faithfully."
)


def user_first(ctx, q, gold_prem=None, gold_concl=None, privileged=False):
    base = f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
    if privileged and gold_prem is not None:
        gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
        base += (f"(For your private reference, a known-correct FOL formalization is:\n"
                 f"```fol\n{gold}\n```\n)\n\n"
                 "Derive your OWN formalization from the natural language as if you had NOT seen the "
                 "reference (never mention it). ")
    return base + "Produce the FOL formalization (premise formulas, then `⊢ conclusion`)."


def _strip_think(text):
    """Drop the verbose <think>...</think> block from an intermediate-round attempt, keeping the
    post-think content (the FOL block + any brief framing). If there's no closing tag, keep as-is."""
    import re
    # remove a leading/embedded <think>...</think> (non-greedy); keep everything after the last </think>
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def solver_feedback(pred, detail, gold_answer):
    """Turn a z3 result into natural repair feedback. None = success (verdict matches gold)."""
    if detail and detail.get("err"):
        e = detail["err"]
        if e == "no_fol_extracted":
            return ("The solver could not find a ```fol``` block in your answer. Re-emit your "
                    "formalization in ONE ```fol``` block (one formula per line, final line `⊢ ...`).")
        if e.startswith("fol2smt"):
            return (f"The solver FAILED TO PARSE your FOL ({e}). There is a syntax error — check "
                    "quantifier scope, parentheses, connectives, predicate arity. Re-emit a corrected "
                    "```fol``` block.")
        return f"The solver errored ({e}). Re-emit a corrected ```fol``` block."
    if pred == gold_answer:
        return None
    return (f"The solver ran your FOL and concluded the statement is **{pred}**, but that is NOT the "
            f"intended logical consequence of the premises. Your translation has a SEMANTIC error — a "
            f"premise or the conclusion is mis-formalized (wrong quantifier, connective, negation, or "
            f"predicate). Reconsider which premise is wrong and re-emit a corrected ```fol``` block.")


def run_one(client, model, it, rounds, max_tokens, temperature, top_p, top_k, privileged, retries=4):
    """Full multi-turn solver loop for ONE problem. Returns (full_trace, last_assistant, n_rounds)."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_first(it["ctx"], it["q"],
                                                    it.get("gold_fol_premises"), it.get("gold_fol_conclusion"),
                                                    privileged)}]
    extra = {"chat_template_kwargs": {"enable_thinking": True}}
    if top_k and top_k > 0:
        extra["top_k"] = top_k
    trace_parts, last = [], ""
    n = 0
    for rnd in range(rounds):
        text = None
        for attempt in range(retries):
            try:
                r = client.chat.completions.create(model=model, messages=msgs,
                                                   temperature=temperature, top_p=top_p,
                                                   max_tokens=max_tokens, extra_body=extra)
                m = r.choices[0].message
                reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None)
                text = (f"<think>\n{reasoning}\n</think>\n{m.content or ''}") if reasoning else (m.content or "")
                break
            except Exception as e:
                if attempt == retries - 1:
                    text = f"__ERROR__ {e}"
                time.sleep(2 * (attempt + 1))
        msgs.append({"role": "assistant", "content": text})   # FULL text -> model context (coherent iteration)
        trace_parts.append(text)                               # raw per-round (compacted at the end)
        last = text
        n = rnd + 1
        pred, detail = verdict_of(text)
        fb = solver_feedback(pred, detail, it["gold_answer"])
        if fb is None or rnd == rounds - 1:
            break
        fbmsg = "SOLVER FEEDBACK: " + fb
        msgs.append({"role": "user", "content": fbmsg})
        trace_parts.append(f"\n[{fbmsg}]\n")
    # COMPACT the stored trace: strip intermediate-round <think> blocks (keep the FOL attempt + the
    # solver feedback), keep FULL reasoning only on the FINAL round. This preserves the verify->repair
    # STRUCTURE while cutting length ~5-10x so it fits the teacher-prompt budget. trace_parts alternates
    # [assistant, feedback, assistant, feedback, ..., final_assistant].
    compact = []
    for j, part in enumerate(trace_parts):
        is_final_assistant = (j == len(trace_parts) - 1)
        if is_final_assistant or part.lstrip().startswith("\n[") or part.lstrip().startswith("["):
            compact.append(part)                               # final answer (full) or a feedback marker
        else:
            compact.append(_strip_think(part))                 # intermediate attempt: drop verbose <think>
    return "\n".join(compact), last, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--privileged", action="store_true")
    ap.add_argument("--rounds", type=int, default=3, help="max repair rounds (incl. first attempt)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)   # Qwen thinking rec
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env) or "EMPTY")
    items = json.load(open(f"data/proverqa_{args.split}.json"))[:args.n]
    print(f"[solver] {len(items)} problems -> {args.model} @ {args.base_url} "
          f"(rounds={args.rounds}, priv={args.privileged}, conc={args.concurrency})", flush=True)

    results = [None] * len(items)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(run_one, client, args.model, it, args.rounds, args.max_tokens,
                          args.temperature, args.top_p, args.top_k, args.privileged): i
                for i, it in enumerate(items)}
        done = 0
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result(); done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(items)} ({(time.time()-t0)/done:.1f}s/problem)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    counts = {"Gold": 0, "Silver": 0, "Rejected": 0}
    fixed = 0
    with open(args.out, "w") as f:
        for it, (trace, last, nr) in zip(items, results):
            a = accept(last, it["gold_answer"], it["ctx"])    # score the FINAL FOL
            counts[a["label"]] += 1
            if a["answer_correct"] and nr > 1:
                fixed += 1                                    # solver loop repaired after >=1 round
            rec = {"id": it["id"], "difficulty": it["difficulty"], "ctx": it["ctx"], "q": it["q"],
                   "gold_answer": it["gold_answer"],
                   "gold_fol_premises": it["gold_fol_premises"],
                   "gold_fol_conclusion": it["gold_fol_conclusion"],
                   "privileged": args.privileged, "teacher": args.model, "solver_rounds": nr,
                   "full_text": trace, "final_fol_text": last,
                   **{k: a[k] for k in ["label", "pred", "answer_correct", "nontrivial", "grounded"]}}
            f.write(json.dumps(rec) + "\n")
    n = len(items); correct = counts["Gold"] + counts["Silver"]
    print(f"[solver] {n} traj | Gold {counts['Gold']} Silver {counts['Silver']} Rejected {counts['Rejected']} "
          f"| answer-correct {correct}/{n} = {correct/n:.1%} | solver-REPAIRED {fixed} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
