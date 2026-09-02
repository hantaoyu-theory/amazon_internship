"""
SFT baseline: fine-tune base Qwen on the privileged teacher's GOLD trajectories.
(Sequent-Prover's SFT stage; OPSD-paper hyperparameters.)

Trains the student to imitate the Gold NL->FOL trajectories. Default source = priv Gold
(the teacher demonstrations); pass --traj results/traj_base.jsonl to SFT on base's own Gold.

Usage (single GPU, LoRA):
  python sft_train.py --traj results/traj_priv.jsonl --out checkpoints/sft_priv
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_common import build_sft_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--traj", default="results/traj_priv.jsonl")
    ap.add_argument("--no-gold-filter", dest="gold_only", action="store_false", default=True,
                    help="train on ALL samples (not just Gold). For SSD: SFT on raw unverified self-samples.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)   # eff batch 32 on 1 GPU
    ap.add_argument("--max-len", type=int, default=9472)   # was 4096 — TRL packing=False truncate_dataset() keeps the FIRST max_len tokens, chopping the assistant tail (final ```fol``` block + ⊢conclusion). At 4096 this truncated 12% of T3-1.7B Gold traces and 72.5% of T1 (235B solver) traces — corrupting the SFT target. 8704 covers T1 solver p99=8285/max=8496 AND all T3 (max 4736); set lower (e.g. 6144) only if memory-bound on a size where T1 isn't trained.
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                    help="comma-separated module names (Qwen default), OR 're:<regex>' for a regex (Gemma-4 "
                         "E-series needs 're:.*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$' "
                         "to attach only to the text tower, skipping its vision tower's Gemma4ClippableLinear).")
    ap.add_argument("--save-steps", type=int, default=0)   # >0 => checkpoint every N steps (keep all) for peak sweep
    ap.add_argument("--untie-embeddings", action="store_true",
                    help="Load with tie_word_embeddings=False. REQUIRED for Gemma-4-31B multi-GPU ZeRO-3: the tied "
                         "lm_head/embedding shares storage → ranks gather ambiguous params → NCCL collective desync "
                         "deadlock at step 0. Untying is SEMANTICALLY NEGLIGIBLE here (LoRA targets q/k/v/o/gate/up/down "
                         "only, never lm_head/embed; the frozen base weights are identical) — it only fixes the "
                         "ZeRO-3 param partition. No effect on Qwen (already untied); flag only for Gemma-31B.")
    args = ap.parse_args()
    _lt = args.lora_targets
    lora_targets = _lt[3:] if _lt.startswith("re:") else _lt.split(",")   # regex str, or list of names

    import torch
    from transformers import AutoTokenizer
    from trl import SFTTrainer, SFTConfig
    from peft import LoraConfig

    tok = AutoTokenizer.from_pretrained(args.model)
    train_ds = build_sft_dataset(args.traj, tok, gold_only=args.gold_only)
    print(f"[sft] {len(train_ds)} Gold examples from {args.traj}")

    peft_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_targets,
    )
    save_kw = (dict(save_strategy="steps", save_steps=args.save_steps, save_total_limit=100)
               if args.save_steps > 0 else dict(save_strategy="epoch", save_total_limit=1))
    cfg = SFTConfig(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_len, bf16=True, gradient_checkpointing=True,
        dataloader_drop_last=True,  # multi-GPU ZeRO-3: even shards across ranks (uneven → collective desync)
        logging_steps=5,
        lr_scheduler_type="linear", warmup_ratio=0.0, report_to=[],
        dataset_text_field="text", packing=False,
        **({} if args.untie_embeddings else
           {"model_init_kwargs": {"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"}}),
        **save_kw,
    )
    # For --untie-embeddings, build the model OBJECT with tie_word_embeddings=False BEFORE the trainer wraps it
    # (can't override config via model_init_kwargs). lm_head is copied from the tied embed weights (identical values).
    model_arg = args.model
    if args.untie_embeddings:
        # Gemma-4-31B is Gemma4ForConditionalGeneration (multimodal wrapper: vision tower + language_model).
        # HF SFTTrainer's stock forward through that wrapper desyncs ZeRO-3's param-gather (rank-divergent
        # gather order over vision+text params). FIX: load the FULL model (proven path), then EXTRACT the
        # text-only Gemma4ForCausalLM (language_model backbone + lm_head, tie=False) so ZeRO-3 partitions a
        # clean vision-free text param set. Semantically identical for our LoRA (q/k/v/o/gate/up/down only).
        import torch as _t
        from transformers import AutoModelForCausalLM, AutoConfig, Gemma4ForCausalLM
        _full = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=_t.bfloat16, attn_implementation="sdpa")
        if type(_full).__name__ == "Gemma4ForCausalLM":
            model_arg = _full   # already text-only
        else:
            _tc = AutoConfig.from_pretrained(args.model).text_config
            _tc.tie_word_embeddings = False
            _txt = Gemma4ForCausalLM(_tc).to(_t.bfloat16)
            # map the multimodal weights: full.model.language_model -> txt.model ; full.lm_head -> txt.lm_head
            lm = _full.model.language_model if hasattr(_full.model, "language_model") else _full.model
            missing, unexpected = _txt.model.load_state_dict(lm.state_dict(), strict=False)
            _txt.lm_head.load_state_dict(_full.lm_head.state_dict())
            print(f"[sft] extracted text-only Gemma4ForCausalLM (missing={len(missing)} unexpected={len(unexpected)}) — "
                  f"vision-free ZeRO-3 partition (Gemma-31B desync fix)")
            del _full; model_arg = _txt
    trainer = SFTTrainer(model=model_arg, args=cfg, train_dataset=train_ds, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(args.out)
    print(f"[sft] saved adapter to {args.out}")


if __name__ == "__main__":
    main()
