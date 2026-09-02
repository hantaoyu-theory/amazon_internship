"""
DPO baseline (Sequent-Prover's preference stage): prefer GOLD trajectories over
Rejected/Silver ones for the same problem. Negatives are the base student's own
wrong/low-quality trajectories (on-policy-ish); chosen are Gold.

Usage:
  python dpo_train.py --out checkpoints/dpo
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_common import build_dpo_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--base-traj", default="results/traj_base.jsonl")
    ap.add_argument("--priv-traj", default="results/traj_priv.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)       # Sequent-Prover DPO beta
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)    # eff batch 32
    ap.add_argument("--max-len", type=int, default=9472)   # was 4096 — truncated ~3% of chosen Gold traces, dropping the final ⊢conclusion + fence (corrupts the positive DPO signal). 6144 keeps all (chosen p99=3909, max prompt=691).
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--save-steps", type=int, default=0)   # >0 => checkpoint every N steps (keep all) for peak sweep
    ap.add_argument("--chosen-priv-only", action="store_true",
                    help="DPO-from-+1: chosen is ALWAYS the priv-traj Gold (the +1 author's reasoning), "
                         "never the student's own Gold. rejected stays the student's own Rejected/Silver.")
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                    help="comma-separated module names (Qwen default), OR 're:<regex>' (Gemma-4 E-series text-tower).")
    ap.add_argument("--untie-embeddings", action="store_true",
                    help="tie_word_embeddings=False — REQUIRED for Gemma-4-31B multi-GPU ZeRO-3 (tied lm_head → gather "
                         "desync deadlock). Semantically negligible (LoRA never targets lm_head/embed). Gemma-31B only.")
    args = ap.parse_args()
    _lt = args.lora_targets
    lora_targets = _lt[3:] if _lt.startswith("re:") else _lt.split(",")

    import torch
    from transformers import AutoTokenizer
    from trl import DPOTrainer, DPOConfig
    from peft import LoraConfig

    tok = AutoTokenizer.from_pretrained(args.model)
    train_ds = build_dpo_dataset(args.base_traj, args.priv_traj, tok, chosen_from_priv_only=args.chosen_priv_only)
    print(f"[dpo] {len(train_ds)} preference pairs (Gold vs Rejected/Silver)"
          + (" | chosen=+1-author Gold only" if args.chosen_priv_only else ""))

    peft_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_targets,
    )
    save_kw = (dict(save_strategy="steps", save_steps=args.save_steps, save_total_limit=100)
               if args.save_steps > 0 else dict(save_strategy="epoch", save_total_limit=1))
    import inspect as _insp
    # trl>=1.x dropped DPOConfig.max_prompt_length (only max_length remains); keep back-compat with the
    # older Qwen-stack trl that still accepts it.
    _mpl = {"max_prompt_length": 1536} if "max_prompt_length" in _insp.signature(DPOConfig.__init__).parameters else {}
    cfg = DPOConfig(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr, beta=args.beta,
        per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_len, **_mpl, bf16=True, gradient_checkpointing=True,
        dataloader_drop_last=True,  # multi-GPU ZeRO-3: even shards across ranks (uneven → collective desync)
        logging_steps=5,
        lr_scheduler_type="linear", warmup_ratio=0.0, report_to=[],
        **({} if args.untie_embeddings else
           {"model_init_kwargs": {"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"}}),
        **save_kw,
    )
    model_arg = args.model
    if args.untie_embeddings:
        from transformers import AutoModelForCausalLM, AutoConfig
        _cfg = AutoConfig.from_pretrained(args.model); _cfg.tie_word_embeddings = False
        if hasattr(_cfg, "text_config"): _cfg.text_config.tie_word_embeddings = False
        model_arg = AutoModelForCausalLM.from_pretrained(
            args.model, config=_cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        print("[dpo] built model with tie_word_embeddings=False (Gemma-31B ZeRO-3 gather-desync fix)")
    # DPO needs a reference model; with LoRA, TRL uses the base (adapter-disabled) as reference.
    trainer = DPOTrainer(model=model_arg, args=cfg, train_dataset=train_ds,
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(args.out)
    print(f"[dpo] saved adapter to {args.out}")


if __name__ == "__main__":
    main()
