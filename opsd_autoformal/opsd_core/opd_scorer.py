"""
OPD teacher-scoring helper: query a SEPARATE served teacher (e.g. Qwen3-32B via `vllm serve`, OpenAI API)
for the per-token logprob it assigns to the STUDENT's sampled tokens — i.e. teacher_log_probs_sampled for
off-policy distillation (OPD).

The teacher is served independently (own GPUs, TP-sharded). Each training step we send, per example,
the token-id sequence [teacher_prompt_ids ++ rollout_ids] with `prompt_logprobs=0` (greedy; returns the
logprob of EACH prompt token under the teacher), then read back the teacher's logprob at exactly the
positions of the student's sampled (rollout) tokens.

Why token-ids (not text): student and teacher share the SAME Qwen tokenizer (vocab 151669), so we pass the
already-tokenized ids directly (vLLM `prompt` accepts list[int]) → NO re-tokenization, NO alignment drift.

vLLM `prompt_logprobs` semantics (validated): for a prompt of N tokens it returns a list of length N whose
i-th entry is a dict {token_id: Logprob} giving the logprob of prompt token i CONDITIONED ON tokens < i
(entry 0 is null — no context). So the logprob of rollout token at absolute position p is prompt_logprobs[p]
keyed by the actual token id at p. We gather those for p in [teacher_prompt_len, teacher_prompt_len+T).
"""
import requests


def _one(base_url, model, token_ids, k, timeout):
    # /v1/completions with prompt as token-id list + prompt_logprobs=K → per prompt position, the teacher's
    # top-K {token_id: logprob} (UNION the actually-taken token). max_tokens=1 (prompt scoring only).
    payload = {
        "model": model,
        "prompt": token_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": k,
    }
    r = requests.post(f"{base_url}/v1/completions", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["prompt_logprobs"]


def _entry_to_dict(entry):
    """Normalize a vLLM prompt_logprobs entry {tid: {'logprob':x,...}} (or {tid: x}) → {int tid: float lp}."""
    out = {}
    for tid, v in entry.items():
        out[int(tid)] = float(v["logprob"] if isinstance(v, dict) else v)
    return out


def score_teacher_topk(base_url, model, teacher_prompt_ids_list, rollout_ids_list, k=20, timeout=180.0):
    """TOP-K teacher scoring for the forward-KL OPD loss. For each (teacher_prompt_ids, rollout_ids) pair,
    return per rollout position the teacher's top-K support as a dict {token_id:int -> logprob:float}
    (vLLM returns top-K ∪ the taken token, so the sampled token's mass is always represented).
    Returns: list (per example) of list (per rollout token) of dict{int->float}. Missing position -> {}."""
    out = []
    for tp_ids, roll_ids in zip(teacher_prompt_ids_list, rollout_ids_list):
        full = list(tp_ids) + list(roll_ids)
        pl = _one(base_url, model, full, k, timeout)   # length == len(full); pl[0] is None
        tpl = len(tp_ids)
        per_tok = []
        for j in range(len(roll_ids)):
            pos = tpl + j
            entry = pl[pos] if pos < len(pl) else None
            per_tok.append(_entry_to_dict(entry) if entry else {})
        out.append(per_tok)
    return out


def score_teacher_logprobs(base_url, model, teacher_prompt_ids_list, rollout_ids_list, timeout=120.0):
    """(LEGACY, taken-token only — kept for the old validation path.) Per rollout position, the teacher's
    logprob at the ACTUAL taken token. Uses top-K under the hood and reads the taken token's entry."""
    topk = score_teacher_topk(base_url, model, teacher_prompt_ids_list, rollout_ids_list, k=20, timeout=timeout)
    out = []
    for per_tok, roll_ids in zip(topk, rollout_ids_list):
        lps = []
        for d, tid in zip(per_tok, roll_ids):
            lps.append(d.get(int(tid), -20.0))
        out.append(lps)
    return out
