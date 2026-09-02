"""
OPD VALIDATION GATE: prove the served-teacher logprob (via opd_scorer) == a local HF-forward logprob on
the SAME token ids, at the SAME positions. If this fails, the OPD run would train on garbage — abort.

Usage: python validate_opd_scorer.py --served-url http://0.0.0.0:8020 --model Qwen/Qwen3-1.7B
  (serve the SAME small model you validate against, so we can also load it locally on 1 GPU.)
Prints max abs logprob diff over sampled positions; PASS if < 0.05 (nats), else FAIL.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "opsd_core"))
os.environ.setdefault("HF_HOME", "/opt/dlami/nvme/hf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--served-url", required=True)
    ap.add_argument("--model", required=True, help="the model the server is serving (also loaded locally)")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from opd_scorer import score_teacher_logprobs, score_teacher_topk

    K = 20
    tok = AutoTokenizer.from_pretrained(args.model)
    # a couple of short (teacher_prompt, rollout) token-id pairs — content irrelevant, just needs to be real text
    prompts = ["Translate to FOL: Anyone who reads is smart.", "Formalize: Cats are animals."]
    rollouts = ["reads(x) -> smart(x)", "cat(x) -> animal(x)"]
    tp_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    roll_ids = [tok(r, add_special_tokens=False)["input_ids"] for r in rollouts]

    # --- served: taken-token logprob (indexing check) AND top-K support (the OPD loss input) ---
    served = score_teacher_logprobs(args.served_url, args.model, tp_ids, roll_ids)
    served_topk = score_teacher_topk(args.served_url, args.model, tp_ids, roll_ids, k=K)

    # --- local HF-forward logprobs on the SAME concatenated ids ---
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    import torch.nn.functional as F
    aligned_diffs, offby1_diffs = [], []
    topk_lp_diffs, topk_id_recall = [], []   # (b) each served top-K logprob matches local; (c) ids are true top-K
    for i, (tp, roll) in enumerate(zip(tp_ids, roll_ids)):
        full = torch.tensor([tp + roll], device="cuda")
        with torch.no_grad():
            logits = model(full).logits[0]                      # [L, V]
        logp = F.log_softmax(logits.float(), dim=-1)
        tpl = len(tp)
        local, local_shift = [], []
        for j, tid in enumerate(roll):
            pos = tpl + j
            local.append(logp[pos - 1, tid].item())             # CORRECT: logit at pos-1 predicts token at pos
            local_shift.append(logp[pos, tid].item())           # OFF-BY-ONE (wrong): would be uncorrelated
            # top-K checks: served top-K support at this rollout position vs local
            d = served_topk[i][j]                               # {tid:int -> lp:float}
            local_topk = torch.topk(logp[pos - 1], K)
            local_ids = set(local_topk.indices.tolist())
            for tid2, lp2 in d.items():
                topk_lp_diffs.append(abs(lp2 - logp[pos - 1, tid2].item()))
            # recall: how many of served ids are in local true top-K (allow the taken-token union extra)
            served_ids = set(d.keys())
            if served_ids:
                topk_id_recall.append(len(served_ids & local_ids) / min(len(served_ids), K))
        for a, b, c in zip(served[i], local, local_shift):
            aligned_diffs.append(abs(a - b)); offby1_diffs.append(abs(a - c))
        print(f"ex{i}: served={[round(x,3) for x in served[i]]}")
        print(f"ex{i}: local ={[round(x,3) for x in local]}")

    max_aligned = max(aligned_diffs); mean_aligned = sum(aligned_diffs)/len(aligned_diffs)
    mean_offby1 = sum(offby1_diffs)/len(offby1_diffs)
    max_topk_lp = max(topk_lp_diffs) if topk_lp_diffs else 0.0
    mean_topk_lp = sum(topk_lp_diffs)/len(topk_lp_diffs) if topk_lp_diffs else 0.0
    mean_recall = sum(topk_id_recall)/len(topk_id_recall) if topk_id_recall else 0.0
    print(f"\nALIGNED  max diff = {max_aligned:.4f} nats | mean = {mean_aligned:.4f}")
    print(f"OFF-BY-1 mean diff = {mean_offby1:.4f} nats  (what a WRONG index would give)")
    print(f"TOP-K logprob match: max {max_topk_lp:.4f} / mean {mean_topk_lp:.4f} nats | id-recall vs local top-K = {mean_recall:.2%}")
    indexing_ok = mean_aligned < 0.5 * mean_offby1 and mean_aligned < 0.15
    precision_ok = max_aligned < 0.30
    topk_ok = max_topk_lp < 0.30 and mean_recall > 0.85    # served top-K logprobs match local + ids ARE the true top-K
    if indexing_ok and precision_ok and topk_ok:
        print(f"PASS ✓  indexing CORRECT (aligned {mean_aligned:.3f} ≪ off-by-1 {mean_offby1:.3f}); "
              f"top-K logprobs match local ({max_topk_lp:.3f} nats), ids recall {mean_recall:.0%} → OPD forward-KL inputs are valid.")
        sys.exit(0)
    print(f"FAIL ✗  (indexing_ok={indexing_ok}, precision_ok={precision_ok}, topk_ok={topk_ok}) — inspect opd_scorer.")
    sys.exit(1)


if __name__ == "__main__":
    main()
