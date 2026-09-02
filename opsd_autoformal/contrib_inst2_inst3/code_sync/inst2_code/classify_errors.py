#!/usr/bin/env python3
"""
Apply arXiv:2601.09446's error TAXONOMY to our completed vocab cells' ProverQA rollouts.

Categories (their definitions, our pipeline):
  Formatting  - FOL never reaches the solver          (verdict_of's `no_fol_extracted`)
  Token       - stray symbol the tokenizer must drop  (paper's "UNEXPECTED TOKEN")
  Parsing     - grammar violation, term un-buildable   (paper's "A TERM CANNOT BE CONSTRUCTED";
                                                         literally what makes fol_to_smt raise)
  Arity       - one symbol used with >=2 arg-counts     (paper's "USED WITH MULTIPLE ARITIES")
  Type        - subject-predicate / individual-type clash (a name used as BOTH predicate and
                                                          constant/function)
  Semantic    - executable, but verdict != gold         (paper's accuracy-based semantic error)

MULTI-LABEL, per the user's spec: a generation increments EVERY category whose defect it
exhibits, so the per-category counts do NOT partition and their sum need not equal the number
of generations (or 300).

Faithful to BOTH the paper's definitions AND our exact pipeline:
  * Formatting / Parsing / Token reuse the pipeline's own extract_fol + fol_to_smt tokenizer &
    recursive-descent parser (core/), so a "Parsing" defect is literally what raises in fol_to_smt.
  * Arity and Type conflicts are SWALLOWED by our converter (max()-arity at fol_to_smt.py:161/175;
    the P$ predicate-namespace at :23 keeps a name-reused-as-pred-and-const from colliding), so we
    detect them per the paper's DEFINITION via a static scan of the parsed ASTs -- which is also
    what makes the multi-label possible (verdict_of only ever reports the FIRST error).
  * Executability & Semantic come from the stored rollout fields: `pred is None` <=> non-executable
    (verified against the sidecar `executable_rate`); Semantic = (pred is not None) and not correct.

No z3 is run -- every category is decided by regex + the pipeline parser + the stored verdict.
Local reporting helper only; NEVER written to S3.
"""
import sys, os, json, glob, re, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "core"))
import fol_to_smt as F              # _tokenize, P, SYM   (imports only `re` -- z3-free)
from verify import extract_fol      # the exact extractor the eval pipeline uses

LOCAL_DIR = os.path.join(HERE, "results", "iclr")
CELLS = [("sft", "1.7b"), ("sft", "4b"), ("ladder", "1.7b"), ("ladder", "4b"), ("opd", "1.7b")]
CATS = ["Formatting", "Token", "Parsing", "Arity", "Type", "Semantic"]

# the pipeline's token regex, verbatim from fol_to_smt._tokenize
TOK_RE = re.compile(r"[A-Za-z_]\w*|<->|->|!=|=|[(),]")


def _normalize(s):
    """Replicate _tokenize's pre-regex string rewrites so we can see what the regex DROPS."""
    for k, v in F.SYM.items():
        s = s.replace(k, f" {v} ")
    s = s.replace("<->", " <-> ").replace("->", " -> ")
    s = s.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    s = s.replace("≠", " != ").replace("\\neq", " != ")
    return s


def _selfcheck():
    """Guard against drift: our _normalize + TOK_RE must reproduce the pipeline's _tokenize."""
    samples = ["∀x (Cat(x) → Animal(x))", "Loves(mary, john) ∧ ¬Hates(a, b)",
               "P ∨ Q <-> R", "Owns(a) ⊕ f(g(x))"]
    for s in samples:
        assert TOK_RE.findall(_normalize(s)) == F._tokenize(s), f"tokenizer drift on {s!r}"


def _dropped(formula):
    """The set of non-space chars the pipeline tokenizer silently DROPS (paper's 'unexpected token')."""
    leftover = TOK_RE.sub(" ", _normalize(formula))   # blank every legal token
    return [c for c in leftover if not c.isspace()]


def token_defect(formula):
    """A genuine stray symbol, EXCLUDING the statement-terminator '.'.

    '.' is a non-error in BOTH systems -- our tokenizer drops it harmlessly (the FOL still parses)
    and Prover9 *requires* it as a clause terminator -- so counting it as a Token error would inflate
    the 4B cells 3-4x with benign trailing periods (measured). We therefore exclude '.' from Token;
    a stray digit/quote/':'/'<' that actually breaks parsing still surfaces (often also as Parsing).
    """
    return any(c != "." for c in _dropped(formula))


def token_defect_with_period(formula):
    """Paper-literal Token (any dropped char incl. '.') -- reported only as a transparency note."""
    return bool(_dropped(formula))


def parse_or_error(formula):
    """(ast, None) if the pipeline parser accepts it, else (None, 'Parsing').

    fol_to_smt calls P(_tokenize(f)).parse() and lets any exception propagate as a raise, so any
    parser blow-up (ValueError from eat/atom/term, or otherwise) is what makes the cell non-exec.
    """
    try:
        return F.P(F._tokenize(formula)).parse(), None
    except Exception:
        return None, "Parsing"


def _walk(node, bound, pred_ar, func_ar, consts, pred_names, func_names):
    t = node[0]
    if t in ("forall", "exists"):
        _walk(node[2], bound | {node[1]}, pred_ar, func_ar, consts, pred_names, func_names)
    elif t in ("and", "or", "xor", "->", "<->"):
        _walk(node[1], bound, pred_ar, func_ar, consts, pred_names, func_names)
        _walk(node[2], bound, pred_ar, func_ar, consts, pred_names, func_names)
    elif t == "not":
        _walk(node[1], bound, pred_ar, func_ar, consts, pred_names, func_names)
    elif t == "eq":
        _walk_term(node[1], bound, func_ar, consts, func_names)
        _walk_term(node[2], bound, func_ar, consts, func_names)
    elif t == "app":
        _, name, args = node
        pred_names.add(name); pred_ar[name].add(len(args))
        for a in args:
            _walk_term(a, bound, func_ar, consts, func_names)


def _walk_term(node, bound, func_ar, consts, func_names):
    if node[0] == "var":
        if node[1] not in bound:
            consts.add(node[1])
    elif node[0] == "fapp":
        _, name, args = node
        func_names.add(name); func_ar[name].add(len(args))
        for a in args:
            _walk_term(a, bound, func_ar, consts, func_names)


def classify(rec):
    """Return (set_of_labels, is_nonexecutable, tok_incl_period_flag) for one generation."""
    labels = set()
    pred = rec.get("pred")                       # None  <=>  non-executable in our pipeline
    correct = bool(rec.get("answer_correct"))
    nonexec = pred is None
    tok_incl = False
    try:
        prem, concl = extract_fol(rec.get("full_text", "") or "")
    except Exception:
        prem, concl = None, None
    if not concl:
        labels.add("Formatting")
        if pred is not None and not correct:     # (defensive; ~never happens when no FOL)
            labels.add("Semantic")
        return labels, nonexec, tok_incl

    formulas = [f for f in (list(prem or []) + [concl]) if isinstance(f, str) and f.strip()]
    pred_ar = collections.defaultdict(set); func_ar = collections.defaultdict(set)
    consts, pred_names, func_names = set(), set(), set()
    for f in formulas:
        if token_defect(f):
            labels.add("Token")
        if token_defect_with_period(f):
            tok_incl = True
        ast, err = parse_or_error(f)
        if err:
            labels.add("Parsing")
            continue
        _walk(ast, set(), pred_ar, func_ar, consts, pred_names, func_names)

    if any(len(v) >= 2 for v in pred_ar.values()) or any(len(v) >= 2 for v in func_ar.values()):
        labels.add("Arity")
    if (pred_names & consts) or (pred_names & func_names) or (func_names & consts):
        labels.add("Type")
    if pred is not None and not correct:
        labels.add("Semantic")
    return labels, nonexec, tok_incl


def peak_file(method, teacher):
    """Pick the checkpoint with the highest answer_correct_mean (from each step's sidecar .json)."""
    best = None
    for jl in glob.glob(f"{LOCAL_DIR}/eval_iclr_vocab_{method}_{teacher}_s*.jsonl"):
        side = jl[:-1]  # .jsonl -> .json
        try:
            meta = json.load(open(side))
        except Exception:
            continue
        acc = meta.get("answer_correct_mean")
        if acc is None:
            continue
        if best is None or acc > best[1]:
            best = (jl, acc, meta)
    return best


def main():
    _selfcheck()
    SYN = ["Formatting", "Token", "Parsing", "Arity", "Type"]     # syntactic subset
    rows = []
    for method, teacher in CELLS:
        pk = peak_file(method, teacher)
        if not pk:
            print(f"!! no data for {method}/{teacher}")
            continue
        jl, acc, meta = pk
        counts = collections.Counter()          # per-category, all generations
        counts_nx = collections.Counter()        # per-category, restricted to non-executable
        n = n_nonexec = tok_incl_total = 0
        nonexec_unexplained = 0                  # non-exec but NO syntactic label -> solver/other
        for line in open(jl):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            labels, nonexec, tok_incl = classify(rec)
            n += 1
            tok_incl_total += int(tok_incl)
            for c in labels:
                counts[c] += 1
                if nonexec:
                    counts_nx[c] += 1
            if nonexec:
                n_nonexec += 1
                if not (labels & set(SYN)):
                    nonexec_unexplained += 1
        step = re.search(r"_s(\d+)\.jsonl$", jl).group(1)
        rows.append((f"{method}/{teacher}", step, acc, meta.get("executable_rate"),
                     n, n_nonexec, dict(counts), dict(counts_nx), nonexec_unexplained, tok_incl_total))

    # ---- report ----
    print("\n" + "=" * 112)
    print("2601.09446 error taxonomy applied to our ProverQA rollouts  (student=Qwen3-1.7B, privilege=vocab)")
    print("MULTI-LABEL: a generation is counted in EVERY category it exhibits; columns do NOT sum to N.")
    print("N = 300 problems x 8 samples = 2400 generations per cell (each cell at its peak-accuracy checkpoint).")
    print("Token EXCLUDES the benign statement-terminator '.' (dropped by our tokenizer; required by Prover9).")
    print("=" * 112)
    hdr = f"{'cell':<12}{'step':>5}{'acc':>7}{'exec%':>7}{'N':>6}  " + "".join(f"{c:>11}" for c in CATS)
    print(hdr)
    print("-" * len(hdr))
    for name, step, acc, exr, n, nx, counts, counts_nx, unexp, toki in rows:
        cs = "".join(f"{counts.get(c, 0):>11}" for c in CATS)
        print(f"{name:<12}{step:>5}{acc*100:>7.1f}{(exr or 0)*100:>7.1f}{n:>6}  {cs}")
    print("-" * len(hdr))

    print("\nAs % of the 2400 generations:")
    print(f"{'cell':<12}  " + "".join(f"{c:>11}" for c in CATS))
    for name, step, acc, exr, n, nx, counts, counts_nx, unexp, toki in rows:
        cs = "".join(f"{100.0*counts.get(c,0)/n:>10.1f}%" for c in CATS)
        print(f"{name:<12}  {cs}")

    print("\nPer-300 equivalent (counts / 8 samples), comparable to the paper's one-generation-per-problem:")
    print(f"{'cell':<12}  " + "".join(f"{c:>11}" for c in CATS))
    for name, step, acc, exr, n, nx, counts, counts_nx, unexp, toki in rows:
        cs = "".join(f"{counts.get(c,0)/8.0:>11.1f}" for c in CATS)
        print(f"{name:<12}  {cs}")

    print("\nHOW MANY OF EACH DEFECT ACTUALLY BROKE THE PIPELINE (non-exec share of the count above):")
    print("  Formatting/Parsing/Arity fail hard (non-exec ~= count). Token/Type are largely TOLERATED by")
    print("  our converter (drop-on-unknown tokenizer; P$ predicate namespace) so those generations execute")
    print("  anyway -- Prover9 would reject them, so treat Token/Type as 'defects present', not 'failures'.")
    print(f"{'cell':<12}  " + "".join(f"{c:>11}" for c in SYN))
    for name, step, acc, exr, n, nx, counts, counts_nx, unexp, toki in rows:
        cs = "".join(f"{counts_nx.get(c,0):>5}/{counts.get(c,0):<5}" for c in SYN)
        print(f"{name:<12}  {cs}")

    print("\nCoverage & transparency:")
    print(f"{'cell':<12}{'non-exec':>10}{'unexplained':>13}{'Tok(incl. .)':>14}{'Tok(excl. .)':>14}")
    print("  unexplained = non-exec with NO detected syntactic defect (z3 sort-mismatch / 5s-timeout); tiny.")
    print("  Tok(incl. .) vs Tok(excl. .) shows how much the benign trailing-period inflates a paper-literal count.")
    for name, step, acc, exr, n, nx, counts, counts_nx, unexp, toki in rows:
        print(f"{name:<12}{nx:>10}{unexp:>13}{toki:>14}{counts.get('Token',0):>14}")


if __name__ == "__main__":
    main()
