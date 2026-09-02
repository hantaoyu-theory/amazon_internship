#!/usr/bin/env python3
"""Generate CLEAN, self-consistent FOL for FOLIO-train via the `claude` CLI (Claude-generated gold).
Resumable (one file per ROW INDEX under /tmp/claudegold), parallel, robust parse + retry.
  python gen_claude_gold.py <workers> <limit>   # limit optional (pilot)
"""
import json, subprocess, re, sys, os
from concurrent.futures import ThreadPoolExecutor
OUT = "/tmp/claudegold"; os.makedirs(OUT, exist_ok=True)
DATA = json.load(open("data/folio_train.json"))
PROMPT = """Formalize the following natural-language logic problem into first-order logic.

PREMISES:
{ctx}

STATEMENT: {q}

Output ONLY a fenced code block ```fol ... ```. Inside it: write each premise on its own line, then a final line beginning with ⊢ for the STATEMENT. Requirements: use ∀ ∃ ∧ ∨ ¬ → and ⊕ (⊕ = exclusive or); write every predicate as Name(args) with a short CamelCase name; constants lowercase; fully balanced parentheses; ONE consistent name per concept (never a spelling/morphological variant); NO English words, set notation, or undefined symbols inside a formula. Formalize faithfully from the premises and statement only — do not assume a truth value."""
FOLBLK = re.compile(r"```(?:fol)?\s*(.*?)```", re.S)
def parse(txt):
    m = FOLBLK.search(txt); body = m.group(1) if m else txt
    prem = []; concl = None
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith("```"): continue
        if s.startswith("⊢"): concl = s.lstrip("⊢").strip()
        elif s.startswith("|-"): concl = s[2:].strip()
        else: prem.append(s)
    return (prem, concl) if (concl and prem) else None
def gen_one(i):
    fn = f"{OUT}/{i:04d}.json"
    if os.path.exists(fn): return
    r = DATA[i]; prompt = PROMPT.format(ctx=r["ctx"], q=r["q"])
    for _ in range(3):
        try:
            out = subprocess.run(["claude", "-p", prompt, "--model", "sonnet"],
                capture_output=True, text=True, timeout=200, stdin=subprocess.DEVNULL).stdout
            p = parse(out)
            if p:
                json.dump({"i": i, "id": r["id"], "premises": p[0], "conclusion": p[1]}, open(fn, "w")); return
        except Exception:
            pass
    json.dump({"i": i, "id": r["id"], "premises": None, "conclusion": None, "failed": True}, open(fn, "w"))
if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    N = int(sys.argv[2]) if len(sys.argv) > 2 else len(DATA)
    todo = [i for i in range(N) if not os.path.exists(f"{OUT}/{i:04d}.json")]
    print(f"generating {len(todo)} (of first {N}) with {W} workers", flush=True)
    with ThreadPoolExecutor(max_workers=W) as ex:
        list(ex.map(gen_one, todo))
    done = [f for f in os.listdir(OUT) if f.endswith(".json")]
    fail = sum(1 for f in done if json.load(open(f"{OUT}/{f}")).get("failed"))
    print(f"done: {len(done)} files, {fail} failed-parse", flush=True)
