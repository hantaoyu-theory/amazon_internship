"""
RLVR autoformalization study harness.

Generates SMT-LIB translations of ProofWriter (facts+rules+statement -> entailment),
solves with z3 in BOTH directions to get a 3-way verdict, scores against gold, and
dumps rich per-rollout data for RQ1 (feasibility), reward-semantics, and faithfulness
analysis.

3-way verdict via dual solve (this also fixes ProofWriter's Unknown label and is the
faithfulness probe):
  the model emits a THEORY block (declarations + facts + rules) and a single
  (assert <statement>) line, tagged so we can split them. We then solve:
    theory + (not statement)  -> unsat  => statement entailed     => "True"
    theory + (statement)      -> unsat  => negation entailed      => "False"
  both sat   => "Unknown"  ;  both unsat => "Inconsistent" (theory self-contradicts)

prompt styles:
  zeroshot  -- instruction only
  fewshot   -- instruction + N worked SMT exemplars (attacks the malformed-SMT rate)
"""
import argparse, json, os, time, statistics, random, re
from collections import defaultdict, Counter

# ---- a worked exemplar (clean ProofWriter -> SMT-LIB) ----------------------
FEWSHOT_EXEMPLARS = [
    {
        "theory": "The cat is green. The cat is nice. If something is green then it is round. If something is round and nice then it is cold.",
        "statement": "The cat is cold.",
        "smt": """(declare-sort Entity 0)
(declare-fun Green (Entity) Bool)
(declare-fun Nice (Entity) Bool)
(declare-fun Round (Entity) Bool)
(declare-fun Cold (Entity) Bool)
(declare-const cat Entity)
; facts
(assert (Green cat))
(assert (Nice cat))
; rules
(assert (forall ((x Entity)) (=> (Green x) (Round x))))
(assert (forall ((x Entity)) (=> (and (Round x) (Nice x)) (Cold x))))
; STATEMENT
(assert (Cold cat))""",
    },
    {
        "theory": "Bob is big. Anne is kind. If someone is big then they are strong. If someone is kind then they are clever.",
        "statement": "Bob is clever.",
        "smt": """(declare-sort Entity 0)
(declare-fun Big (Entity) Bool)
(declare-fun Kind (Entity) Bool)
(declare-fun Strong (Entity) Bool)
(declare-fun Clever (Entity) Bool)
(declare-const bob Entity)
(declare-const anne Entity)
; facts
(assert (Big bob))
(assert (Kind anne))
; rules
(assert (forall ((x Entity)) (=> (Big x) (Strong x))))
(assert (forall ((x Entity)) (=> (Kind x) (Clever x))))
; STATEMENT
(assert (Clever bob))""",
    },
]

INSTRUCTION = (
    "You translate logic problems into SMT-LIB v2 for the z3 solver.\n"
    "Given FACTS and RULES and a STATEMENT, output a COMPLETE SMT-LIB program that:\n"
    "  - declares a sort Entity and one boolean function per predicate,\n"
    "  - declares a constant per named entity,\n"
    "  - asserts each fact and each rule (rules as universally-quantified implications),\n"
    "  - ends with exactly one line `(assert <statement>)` formalizing the STATEMENT "
    "verbatim (do NOT negate it, do NOT add check-sat).\n"
    "Use the marker comment `; STATEMENT` on the line immediately before the statement assertion.\n"
    "Put ONLY the SMT-LIB inside a single ```smt ... ``` block."
)


def build_prompt(theory, statement, n_shot):
    parts = [INSTRUCTION, ""]
    for ex in FEWSHOT_EXEMPLARS[:n_shot]:
        parts.append(f"FACTS AND RULES:\n{ex['theory']}\n\nSTATEMENT: {ex['statement']}\n")
        parts.append(f"```smt\n{ex['smt']}\n```\n")
    parts.append(f"FACTS AND RULES:\n{theory}\n\nSTATEMENT: {statement}\n")
    return "\n".join(parts)


def extract_smt(text):
    m = re.search(r"```(?:smt|smtlib|smt2|lisp|scheme)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    lo = re.search(r"\((?:declare|set-logic|set-option)", text)
    if lo:
        return text[lo.start():].strip()
    return None


def split_theory_statement(smt):
    """Split emitted program into (theory_block, statement_assertion) using the
    ; STATEMENT marker; fallback: last (assert ...) is the statement."""
    if smt is None:
        return None, None
    # strip any check-sat the model added
    smt = re.sub(r"\(check-sat\)\s*", "", smt)
    idx = smt.find("; STATEMENT")
    if idx != -1:
        theory = smt[:idx].strip()
        rest = smt[idx:]
        m = re.search(r"\(assert\b.*\)\s*$", rest, re.DOTALL)
        stmt = m.group(0).strip() if m else None
        return theory, stmt
    # fallback: last top-level assert
    asserts = list(re.finditer(r"\(assert\b", smt))
    if not asserts:
        return smt, None
    last = asserts[-1].start()
    return smt[:last].strip(), smt[last:].strip()


def _inner_of_assert(assert_str):
    """Return the formula inside (assert <formula>)."""
    s = assert_str.strip()
    if not s.startswith("(assert"):
        return None
    inner = s[len("(assert"):].rstrip()
    if inner.endswith(")"):
        inner = inner[:-1]
    return inner.strip()


def _tokenize_sexpr(smt):
    toks = []; i = 0; n = len(smt)
    while i < n:
        c = smt[i]
        if c in "()":
            toks.append(c); i += 1
        elif c == ";":
            j = smt.find("\n", i); i = n if j < 0 else j
        elif c.isspace():
            i += 1
        else:
            j = i
            while j < n and not smt[j].isspace() and smt[j] not in "();":
                j += 1
            toks.append(smt[i:j]); i = j
    return toks


_SMT_BUILTINS = {"assert", "forall", "exists", "and", "or", "not", "=>", "=", "ite",
                 "let", "distinct", "xor", "<=>", "check-sat", "declare-fun",
                 "declare-const", "declare-sort", "set-logic", "set-option", "true",
                 "false", "-", "+", "*", "/", "<", ">", "<=", ">=", "mod", "abs"}


def undeclared_symbols(smt):
    """Robust s-expr scan: return {name: arity} for applied symbols that are neither
    declared nor bound (quantifier) variables nor builtins."""
    toks = _tokenize_sexpr(smt)
    n = len(toks)
    declared = set(); bound = set(); applied = {}
    for k, t in enumerate(toks):
        if t == "(" and k + 1 < n:
            head = toks[k + 1]
            if head in ("declare-fun", "declare-const", "declare-sort") and k + 2 < n:
                declared.add(toks[k + 2])
            elif head in ("forall", "exists") and k + 2 < n and toks[k + 2] == "(":
                depth = 0; m = k + 2
                while m < n:
                    if toks[m] == "(":
                        depth += 1
                        if depth == 2 and m + 1 < n and toks[m + 1] not in "()":
                            bound.add(toks[m + 1])
                    elif toks[m] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    m += 1
    for k, t in enumerate(toks):
        if t == "(" and k + 1 < n:
            head = toks[k + 1]
            if head in _SMT_BUILTINS or head in "()":
                continue
            m = k + 2; depth = 0; ar = 0
            while m < n:
                if toks[m] == "(":
                    if depth == 0:
                        ar += 1
                    depth += 1
                elif toks[m] == ")":
                    if depth == 0:
                        break
                    depth -= 1
                else:
                    if depth == 0:
                        ar += 1
                m += 1
            if head not in declared and head not in bound:
                applied[head] = ar
    return applied


def _auto_declare(smt):
    """Prepend declarations for undeclared applied symbols (tolerant mode)."""
    missing = undeclared_symbols(smt)
    if not missing:
        return smt
    sortm = re.search(r"\(declare-sort\s+([A-Za-z0-9_]+)", smt)
    sort = sortm.group(1) if sortm else "Entity"
    decls = []
    if not sortm:
        decls.append(f"(declare-sort {sort} 0)")
    for nm, ar in sorted(missing.items()):
        if ar == 0:
            decls.append(f"(declare-const {nm} {sort})")
        else:
            decls.append(f"(declare-fun {nm} ({' '.join([sort]*ar)}) Bool)")
    last = None
    for mm in re.finditer(r"\(declare-sort[^)]*\)", smt):
        last = mm
    ins = last.end() if last else 0
    return smt[:ins] + "\n" + "\n".join(decls) + "\n" + smt[ins:]


def solve_direction(theory, statement_assert, negate, timeout_s, tolerant=False):
    """Solve theory + (statement or not statement). Returns (result, time).
    tolerant=True auto-declares undeclared symbols (a reward-design choice: it
    forgives missing-declaration bugs but lets dropped predicates float free)."""
    import z3
    inner = _inner_of_assert(statement_assert)
    if inner is None:
        return "parse_error", 0.0
    stmt_line = f"(assert (not {inner}))" if negate else f"(assert {inner})"
    program = f"{theory}\n{stmt_line}\n(check-sat)"
    if tolerant:
        program = _auto_declare(program)
    try:
        ctx = z3.Context(); s = z3.Solver(ctx=ctx)
        s.set("timeout", int(timeout_s * 1000))
        t0 = time.perf_counter()
        s.from_string(program)
        r = str(s.check())
        dt = time.perf_counter() - t0
        if r == "unknown":
            return ("timeout" if dt >= timeout_s * 0.9 else "unknown"), dt
        return r, dt
    except Exception as e:
        return f"error:{type(e).__name__}", 0.0


def verdict(theory, stmt_assert, timeout_s, tolerant=False):
    """3-way verdict via dual solve. Returns (pred, detail)."""
    if theory is None or stmt_assert is None:
        return None, {"err": "split_fail"}
    r_neg, t1 = solve_direction(theory, stmt_assert, negate=True, timeout_s=timeout_s, tolerant=tolerant)   # unsat => True
    r_pos, t2 = solve_direction(theory, stmt_assert, negate=False, timeout_s=timeout_s, tolerant=tolerant)  # unsat => False
    detail = {"r_neg": r_neg, "r_pos": r_pos, "solve_time": round(t1 + t2, 6)}
    if r_neg.startswith("error") or r_neg == "parse_error" or r_pos.startswith("error") or r_pos == "parse_error":
        return None, detail  # malformed
    # SOUNDNESS FIX: "Unknown" (FOLIO's third label) means BOTH directions are
    # genuinely SAT (conclusion consistent but not forced). z3's own `unknown`/
    # `timeout` means the SOLVER GAVE UP (FOL is only semi-decidable, z3 is
    # incomplete) — that is NOT the FOLIO "Unknown" label and must not be scored
    # as a confident verdict. Treat solver-failure as invalid (None) instead, so a
    # lucky timeout on an Unknown-gold item is no longer counted correct.
    if r_neg == "unsat" and r_pos == "unsat":
        return "Inconsistent", detail  # theory self-contradicts
    if r_neg == "unsat":
        return "True", detail   # sound: theory ∧ ¬C unsat ⟹ C entailed (valid even if r_pos timed out)
    if r_pos == "unsat":
        return "False", detail  # sound: theory ∧ C unsat ⟹ ¬C entailed
    if r_neg == "sat" and r_pos == "sat":
        return "Unknown", detail   # genuine: neither entailed nor contradicted
    # neither direction proved unsat AND not both-sat -> ≥1 check returned
    # z3 'unknown'/'timeout' (solver gave up). NOT the FOLIO Unknown label -> invalid.
    return None, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--n-shot", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--z3-timeout", type=float, default=10.0)
    ap.add_argument("--enable-thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    ap.add_argument("--outdir", default="rlvr_out")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from datasets import load_dataset
    from concurrent.futures import ThreadPoolExecutor

    ds = load_dataset("tasksource/proofwriter", split="validation")
    rng = random.Random(args.seed)
    idxs = rng.sample(range(len(ds)), min(args.num_prompts, len(ds)))
    if args.num_shards > 1:
        idxs = idxs[args.shard_id::args.num_shards]

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts, metas = [], []
    for i in idxs:
        ex = ds[i]
        user = build_prompt(ex["theory"], ex["question"], args.n_shot)
        text = tok.apply_chat_template([{"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=args.enable_thinking)
        prompts.append(text)
        metas.append({"dataset_idx": i, "gold": str(ex.get("answer"))})

    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_mem, seed=args.seed,
              max_model_len=args.max_tokens + 4096)
    sp = SamplingParams(n=args.group_size, temperature=args.temperature,
                        top_p=args.top_p, max_tokens=args.max_tokens)
    t0 = time.time(); outs = llm.generate(prompts, sp); gen_wall = time.time() - t0

    rollouts = []
    for pi, out in enumerate(outs):
        for ri, comp in enumerate(out.outputs):
            smt = extract_smt(comp.text)
            theory, stmt = split_theory_statement(smt)
            rollouts.append({
                "prompt_idx": pi, "dataset_idx": metas[pi]["dataset_idx"],
                "gold": metas[pi]["gold"], "rollout_idx": ri,
                "gen_tokens": len(comp.token_ids),
                "finish_reason": comp.finish_reason,
                "smt_present": smt is not None,
                "split_ok": (theory is not None and stmt is not None),
                "_theory": theory, "_stmt": stmt,
            })

    def _score(r):
        pred, detail = verdict(r["_theory"], r["_stmt"], args.z3_timeout)
        r["pred"] = pred
        r["verdict_detail"] = detail
        r["correct"] = (pred is not None and pred == r["gold"])
        return r
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(_score, rollouts))

    with open(os.path.join(args.outdir, "rollouts.jsonl"), "w") as f:
        for r in rollouts:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n")

    # ---- metrics ----
    n = len(rollouts)
    valid = sum(1 for r in rollouts if r["pred"] is not None)
    correct = sum(1 for r in rollouts if r["correct"])
    groups = defaultdict(list)
    for r in rollouts:
        groups[r["dataset_idx"]].append(1 if r["correct"] else 0)
    dead = sum(1 for g in groups.values() if len(set(g)) == 1)
    allwrong = sum(1 for g in groups.values() if sum(g) == 0)
    passG = sum(1 for g in groups.values() if any(g))
    pred_dist = Counter(r["pred"] for r in rollouts)
    gold_dist = Counter(r["gold"] for r in rollouts)

    summary = {
        "n_shot": args.n_shot, "thinking": args.enable_thinking,
        "num_prompts": len(groups), "group_size": args.group_size,
        "total_rollouts": n, "gen_wall_s": round(gen_wall, 1),
        "smt_present_frac": round(sum(r["smt_present"] for r in rollouts) / n, 4),
        "split_ok_frac": round(sum(r["split_ok"] for r in rollouts) / n, 4),
        "valid_verdict_frac": round(valid / n, 4),
        "accuracy_all": round(correct / n, 4),
        "accuracy_among_valid": round(correct / max(valid, 1), 4),
        "pass@G": round(passG / len(groups), 4),
        "dead_group_frac": round(dead / len(groups), 4),
        "dead_all_wrong": allwrong, "dead_total": dead,
        "live_group_frac": round((len(groups) - dead) / len(groups), 4),
        "pred_distribution": dict(pred_dist),
        "gold_distribution": dict(gold_dist),
        "mean_gen_tokens": round(statistics.mean(r["gen_tokens"] for r in rollouts), 1),
    }
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
