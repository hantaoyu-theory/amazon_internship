"""
OPSD: On-Policy Self-Distillation for NL->FOL autoformalization on ProverQA.

The student (NL only) generates an on-policy FOL trajectory each step; the privileged teacher
(same model, sees the GOLD FOL, via disabled-LoRA fixed-teacher) scores those same tokens; loss
= per-token forward KL(teacher || student) over the student's generated tokens. No reward/labels
needed (pure distillation). Matches the OPSD paper's main config (beta=0 forward KL, fixed teacher,
1 on-policy rollout, jsd_token_clip=0.05).

Uses the OPSD repo's OPSDTrainer (opsd_core/opsd_trainer.py) with OUR ProverQACollator (FOL prompts).

Usage (1 GPU, vLLM colocate):
  python opsd_train.py --out checkpoints/opsd
"""
import argparse, json, os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# NVSwitch (multi-GPU H100) + vLLM custom all-reduce crash (custom_all_reduce.cuh:453) on tp>1.
# In COLOCATE mode the vLLM engine runs in-process under accelerate, so setting this here DOES reach
# the colocate tp workers (the server path can't — its workers are a separate process). Harmless at tp=1.
os.environ.setdefault("VLLM_DISABLE_CUSTOM_ALL_REDUCE", "1")
# Per-rank vLLM compile-cache dir: N colocated OPCD rollout engines (one per rank) racing on ONE shared
# cache -> intermittent cold-cache deadlock on this NVSwitch p5 box. One dir per LOCAL_RANK avoids the race.
os.environ.setdefault("VLLM_CACHE_ROOT", f"/opt/dlami/nvme/vcache_rk{os.environ.get('LOCAL_RANK', '0')}")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "opsd_core"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)        # eff batch 32
    ap.add_argument("--max-completion", type=int, default=8192)   # UNIFIED budget (was 1024 -- a silent truncation trap)
    ap.add_argument("--max-prompt", type=int, default=1536)        # student prompt (NL only) budget
    ap.add_argument("--teacher-max-prompt", type=int, default=12288)  # teacher prompt embeds full trace (tier1/2); left-truncated to keep the final FOL
    ap.add_argument("--temperature", type=float, default=1.1)
    # SCORER temperature: applied to the TEACHER logits only (student + on-policy rollouts keep
    # --temperature). None => shared temperature (original behaviour). Set it (e.g. 1.0) to make the
    # base-privilege SELF cell non-degenerate: with identical weights AND a byte-identical teacher
    # prompt the forward-KL gradient is analytically zero, so it otherwise trains on bf16 noise only.
    ap.add_argument("--teacher-temperature", type=float, default=None)
    ap.add_argument("--beta", type=float, default=0.0)           # 0 = forward KL (paper main)
    # Per-token JSD/KL clamp. Pass "off" (or a non-positive value) to disable the clamp ENTIRELY --
    # that sets jsd_token_clip=None so the `jsd.clamp(max=...)` is skipped rather than executed with a
    # huge sentinel. The old 1e9 sentinel was numerically a no-op but still ran the clamp and, more
    # importantly, recorded "clip=1e9" in the config, which reads as "clipping on" in the logs.
    ap.add_argument("--jsd-clip", default=0.05,
                    help="per-token KL clamp; 'off'/<=0 => no clamp at all (token_clip=None)")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                    help="comma-separated module names (Qwen default), OR 're:<regex>' (Gemma-4 E-series text-tower).")
    ap.add_argument("--gpu-mem", type=float, default=0.5)        # leave room for vLLM colocate
    ap.add_argument("--teacher-thinking", action="store_true", default=True)
    ap.add_argument("--no-teacher-thinking", dest="teacher_thinking", action="store_false")
    ap.add_argument("--student-thinking", action="store_true", default=True)
    ap.add_argument("--no-student-thinking", dest="student_thinking", action="store_false")
    ap.add_argument("--off-policy-static", action="store_true",
                    help="SOFT-SFT control: skip on-policy generation; teacher-force BOTH student and teacher "
                         "on the fixed privileged-Gold TRACE (row.full_text) and run the SAME forward-KL. "
                         "Isolates the soft-KL objective from on-policy-ness (vs hard-CE SFT). NO vLLM needed. "
                         "Requires a traj with full_text (e.g. --dataset the traj_priv path).")
    ap.add_argument("--static-traj", default=None,
                    help="off-policy-static: JSONL with per-row full_text traces to distill on (traj_priv_<sz>).")
    ap.add_argument("--hard-ce", action="store_true",
                    help="TRUE SFT baseline via the OPSD forward: plain cross-entropy vs the static Gold trace "
                         "(implies --off-policy-static). The ONLY way to train a hard-CE SFT on Gemma-4-31B multi-GPU "
                         "(HF SFTTrainer's stock forward desyncs ZeRO-3 on the multimodal arch; this reuses gold-OPSD's "
                         "proven forward). NOT a distillation — just CE, so it matches our hard-SFT baseline semantics.")
    ap.add_argument("--untie-embeddings", action="store_true", help="tie_word_embeddings=False (Gemma-31B ZeRO-3).")
    ap.add_argument("--no-gold-filter", action="store_true",
                    help="off-policy-static: distill on the privileged-self trace for ALL 1200 problems, not "
                         "just Gold-labeled ones (matches OPSD's full-coverage; removes the model-capability "
                         "confound where weak models train on a smaller/easier Gold subset). For tier-1 ladder "
                         "it also drops the author-Gold filter (uses all author traces).")
    ap.add_argument("--no-vllm", action="store_true",
                    help="ON-POLICY OPSD without vLLM: generate rollouts via HF model.generate "
                         "(the trainer's generate_on_policy_outputs path) instead of vLLM. Needed for "
                         "Gemma-4-12B (gemma4_unified) whose vLLM path is blocked on this driver "
                         "(vLLM<0.20 lacks the Unified class; vLLM>=0.20 needs CUDA-13/driver-580+). "
                         "Slower per step but fully on-policy (fixed teacher = LoRA-disabled base, same as vLLM path).")
    ap.add_argument("--vllm-mode", default="colocate", choices=["colocate", "server"])
    ap.add_argument("--vllm-tp", type=int, default=1,
                    help="colocate vLLM tensor-parallel size. For 32B on a single node, colocate at tp=1 OOMs "
                         "(full unsharded engine + ZeRO-3 don't fit); set --vllm-tp 2 (or more) to SHARD the "
                         "colocated engine across train GPUs. Must divide num_processes.")
    ap.add_argument("--vllm-sleep", action="store_true",
                    help="colocate: offload the vLLM engine (weights+cache) during the optimizer step (sleep "
                         "level 2), waking it for generation. Frees memory so a sharded 32B engine coexists with "
                         "ZeRO-3 training; adds a small host<->device wake latency per step.")
    ap.add_argument("--vllm-server-host", default="0.0.0.0")
    ap.add_argument("--vllm-server-port", type=int, default=8001)
    ap.add_argument("--vllm-server-timeout", type=float, default=600.0)
    ap.add_argument("--save-steps", type=int, default=25)       # OPSD checkpoints every 25 steps
    ap.add_argument("--save-limit", type=int, default=20)       # keep many (eval the early-peak)
    ap.add_argument("--max-steps", type=int, default=150)       # OPSD peaks ~50-100; cap at 150 (never trains to 516)
    ap.add_argument("--seed", type=int, default=42)             # training seed (dataloader shuffle). For multi-seed
                                                                # replicates: pass a distinct --seed per run. eval is
                                                                # greedy (temp0) so seed only affects TRAINING order.
    ap.add_argument("--tier", type=int, default=3, choices=[1, 2, 3],
                    help="3=teacher sees gold FOL only; 2=teacher sees a frontier reasoning trace; "
                         "1=teacher sees a SOLVER-INTERACTIVE (derive->z3->repair) trace")
    ap.add_argument("--skeleton", action="store_true",
                    help="SKELETON-HINTED privilege: teacher sees the gold-FOL STRUCTURE (predicate names "
                         "hidden as P1,P2,...; operators/quantifiers/entities kept) — weaker than tier-3 gold-FOL. "
                         "Uses the tier-3 gold-FOL dataset path; overrides the tier-3 teacher prompt. "
                         "(Equivalent to --hint skeleton.)")
    ap.add_argument("--teacher-url", default=None,
                    help="OPD: base URL of a SEPARATE served teacher (e.g. http://0.0.0.0:8020 serving Qwen3-32B). "
                         "When set, the teacher forward is a logprob query to this server (off-policy distillation "
                         "from a bigger model); forces the PG loss. Use with --hint opd (no-privilege teacher prompt).")
    ap.add_argument("--teacher-model", default=None, help="OPD served teacher model name (e.g. Qwen/Qwen3-32B).")
    ap.add_argument("--teacher-model-path", default=None,
                    help="CROSS-MODEL soft-SFT: a SEPARATE frozen LOCAL teacher (e.g. Qwen/Qwen3-4B) whose "
                         "distribution the student is KL'd toward over the static trace. Teacher forward runs "
                         "through THIS model (privileged prompt ++ trace tokens). None = self-teacher (LoRA off).")
    ap.add_argument("--teacher-topk", type=int, default=20,
                    help="OPD: top-K of the served teacher's distribution to distill against (forward-KL over "
                         "the K support). K>=2 required (K=1 can't form a KL). Default 20.")
    ap.add_argument("--hide-frac", type=float, default=0.5,
                    help="SKELETON+ (--hint partial): fraction of predicate names to HIDE (rename->P#), rest kept "
                         "real. 0.0=gold, 1.0=skeleton; interpolates between them. Hidden set deterministic per problem.")
    ap.add_argument("--hint", default=None,
                    choices=["skeleton", "vocab", "mapping", "contrastive", "ungrouped", "diagnostic", "diagnostic_skel", "opd", "partial", "canonical", "gold_vocab", "gold_vocab_xor", "gold_xor", "base_xor", "base_fadrop", "base_fadrop_think", "base_symcopy", "base_chain", "base_complete", "base_combo", "base_derive", "base_complete_fa", "base_complete_all", "base_faithful", "base_onepremise", "base_complete_derive", "base_maxfmt", "base_complete_ground", "base_complete_neg", "base_complete_nohalluc", "base_goldshape", "base_complete_concise", "base_groundfacts", "base_verify", "base_fascope", "base_coref", "base_verbatim", "base_syntax", "base_xor_syntax", "base_all5", "gold_coref"],
                    help="WEAKER/CONTRASTIVE/DIAGNOSTIC privilege on the gold-FOL dataset path (overrides tier-3 teacher "
                         "prompt): skeleton=structure only (predicates->P1,P2,...); vocab=predicate SET only; "
                         "contrastive=gold FOL + a plausible-wrong FOL (Apple 2605.10889); ungrouped=R2, skeleton minus "
                         "grouping parens; diagnostic=gold + the (frozen-base) STUDENT's own attempt, teach the diff "
                         "(needs --student-traj); diagnostic_skel=same at the SKELETON level. All use --tier 3's dataset.")
    ap.add_argument("--reinforce-gold", action="store_true",
                    help="LADDER+REINFORCE (tier-1 only): prepend the explicit gold FOL block (tier-3 style, "
                         "labeled known-correct) BEFORE the reasoning trace, so the priv-student sees gold "
                         "prominently up front AND as the trace's endpoint. Tests whether re-stating gold helps.")
    ap.add_argument("--student-traj", default=None,
                    help="JSONL of the frozen-base student's own rollouts (results/traj_base_<sz>.jsonl), joined by "
                         "(ctx,q) and parsed via verify.extract_fol; required for --hint diagnostic/diagnostic_skel.")
    ap.add_argument("--teacher-traj", default=None,
                    help="JSONL of teacher traces for --tier 1 or 2 (frontier/solver); joined by id, Gold only")
    ap.add_argument("--data", default="data/proverqa_train.json",
                    help="train set (JSON list of {ctx,q,gold_answer,gold_fol_premises,gold_fol_conclusion}); "
                         "e.g. data/prontoqa_train.json for the ProntoQA replication")
    args = ap.parse_args()
    # --jsd-clip: "off" / <=0  => None (clamp skipped entirely); otherwise the float threshold.
    if isinstance(args.jsd_clip, str) and args.jsd_clip.strip().lower() in ("off", "none", ""):
        _JSD_CLIP = None
    else:
        _JSD_CLIP = float(args.jsd_clip)
        if _JSD_CLIP <= 0:
            _JSD_CLIP = None
    print(f"[opsd] per-token KL clamp: {'OFF (no clamp)' if _JSD_CLIP is None else _JSD_CLIP}")
    if args.hard_ce:
        args.off_policy_static = True   # hard-CE teacher-forces on the static trace (same token source as soft-SFT)
    _lt = args.lora_targets
    lora_targets = _lt[3:] if _lt.startswith("re:") else _lt.split(",")   # regex str, or list of names

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from peft import LoraConfig
    from trl.experimental.gold import GOLDConfig
    from opsd_trainer import OPSDTrainer
    from proverqa_collator import ProverQACollator

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = json.load(open(args.data))
    if args.tier in (1, 2):
        # Tier 1/2: teacher conditions on a reasoning trace (solver-interactive / frontier).
        # Join the Gold trace per problem; the collator renders it in the teacher prompt (reason_first
        # "Reference Solution" block). Tier 1 = gen_solver.py trace, Tier 2 = gen_frontier.py trace.
        assert args.teacher_traj, "--tier 1/2 requires --teacher-traj"
        # NOTE: `id` is NOT unique in ProverQA (1200 records share only 495 ids; max dup=3, distinct
        # ctx/q per dup). Keying the join on id mis-matches ~60% of traces to the WRONG problem
        # (656/1095 mis-joined). Key on the composite (ctx, q), which IS unique (1200/1200) → exactly
        # 788 Gold problems join with their CORRECT teacher trace. (Fixes a silent Tier-1/2 corruption.)
        ftr = {}
        for line in open(args.teacher_traj):
            r = json.loads(line)
            # ALL-1200 rule (fair comparison, no capability confound): with --no-gold-filter keep EVERY
            # author trace regardless of correctness; only the default (historical) path restricts to Gold.
            if (args.no_gold_filter or r["label"] == "Gold") and r.get("full_text"):
                ftr[(r["ctx"], r["q"])] = r["full_text"]   # FULL reasoning trace (tier1: derive->verify->repair)
        # OFF-POLICY-STATIC + tier-1 (soft-SFT-ladder): the student teacher-forces on the SAME author trace
        # the teacher conditions on (both = the +1-author's full_text). This is the off-policy sibling of
        # on-policy ladder-OPSD (there the student ROLLS OUT and the teacher scores with the author trace;
        # here the student is teacher-forced on the author trace and the teacher scores the SAME tokens).
        # full_text is emitted per-row so the collator's off_policy_static path builds static_completion_ids.
        ds = Dataset.from_list([{"ctx": r["ctx"], "q": r["q"], "frontier_trace": ftr[(r["ctx"], r["q"])],
                                 "gold_fol_premises": r["gold_fol_premises"],
                                 "gold_fol_conclusion": r["gold_fol_conclusion"],
                                 "gold_answer": r.get("gold_answer", ""),
                                 "full_text": ftr[(r["ctx"], r["q"])] if args.off_policy_static else ""}
                                for r in rows if (r["ctx"], r["q"]) in ftr])
        print(f"[opsd] TIER {args.tier}: {len(ds)}/{len(rows)} problems have an author teacher trace"
              + (" (ALL-traces, no-gold-filter)" if args.no_gold_filter else " (Gold-only)")
              + (" (OFF-POLICY-STATIC: teacher-forcing on the author trace)" if args.off_policy_static else ""))
    else:
        # STATIC DIAGNOSTIC hints (--hint diagnostic / diagnostic_skel) need the frozen-base STUDENT's
        # own prior FOL per problem, joined by (ctx,q) from --student-traj (results/traj_base_<sz>.jsonl)
        # and parsed via verify.extract_fol. Other tier-3/hint modes ignore student_fol (None).
        sfol = {}
        if args.student_traj:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
            from verify import extract_fol
            n_parse = 0
            for line in open(args.student_traj):
                r = json.loads(line)
                p, c = extract_fol(r["full_text"])
                if c is not None:
                    sfol[(r["ctx"], r["q"])] = "\n".join(p) + f"\n⊢ {c}"   # rendered student FOL block
                    n_parse += 1
            print(f"[opsd] DIAGNOSTIC: joined {n_parse} parseable base-student attempts from {args.student_traj}")
        # OFF-POLICY-STATIC (soft-SFT): join the fixed privileged-Gold TRACE per problem from --static-traj
        # (same traj_priv_<sz> our HARD SFT trains on) so the collator can teacher-force on it.
        ftext = {}
        if args.off_policy_static:
            assert args.static_traj, "--off-policy-static requires --static-traj (traj_priv_<sz>.jsonl)"
            for line in open(args.static_traj):
                r = json.loads(line)
                # --no-gold-filter: use the privileged-self trace for ALL problems (matches OPSD's 1200-problem
                # coverage; removes the model-capability confound where small models get a smaller Gold set).
                # Default (Gold-only) keeps the historical behavior. In BOTH cases we distill the privileged
                # teacher's scoring of the trace — consistent with OPSD, which distills regardless of correctness.
                keep = r.get("full_text") and (args.no_gold_filter or r.get("label") == "Gold")
                if keep:
                    ftext[(r["ctx"], r["q"])] = r["full_text"]
            rows = [r for r in rows if (r["ctx"], r["q"]) in ftext]
            print(f"[opsd] OFF-POLICY-STATIC: {len(rows)} problems "
                  f"({'ALL-traces' if args.no_gold_filter else 'Gold-only'}) from {args.static_traj}")
        ds = Dataset.from_list([{"ctx": r["ctx"], "q": r["q"],
                                 "gold_fol_premises": r["gold_fol_premises"],
                                 "gold_fol_conclusion": r["gold_fol_conclusion"],
                                 "gold_answer": r.get("gold_answer", ""),
                                 "student_fol": sfol.get((r["ctx"], r["q"])),
                                 "full_text": ftext.get((r["ctx"], r["q"]), "")} for r in rows])
        print(f"[opsd] TIER 3: {len(ds)} train problems"
              + (f" ({sum(1 for r in rows if (r['ctx'],r['q']) in sfol)} with a student attempt)" if sfol else ""))

    peft_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_targets,
    )
    cfg = GOLDConfig(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
        # max_length governs STUDENT generation (vLLM max_model_len + student-prompt trunc). The teacher
        # prompt is tokenized separately in the collator with its own (larger) teacher_max_length, so it
        # does NOT need to inflate max_length here (that would oversize the vLLM server needlessly).
        max_completion_length=args.max_completion, max_length=args.max_prompt + args.max_completion,
        temperature=args.temperature, top_p=0.95, top_k=20, beta=args.beta, lmbda=1.0,
        bf16=True, gradient_checkpointing=True, logging_steps=2,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_limit,
        max_steps=args.max_steps, lr_scheduler_type="linear", report_to=[], seed=args.seed, data_seed=args.seed,
        # NOTE: warmup_ratio=0.0 was dropped — it is a no-op (0 warmup = default) and tf5's TrainingArguments
        # (needed for Ministral/ministral3) removed the field; behaviour-neutral for the tf4 Qwen env too.
        max_grad_norm=0.1, use_vllm=(not args.off_policy_static and not args.no_vllm), vllm_mode=args.vllm_mode,  # static path needs NO generation; --no-vllm forces HF model.generate rollouts (12B)
        vllm_gpu_memory_utilization=args.gpu_mem,           # colocate-only
        vllm_tensor_parallel_size=args.vllm_tp,             # colocate: shard the engine across train GPUs (32B needs >1)
        vllm_enable_sleep_mode=args.vllm_sleep,             # colocate: offload engine during optimizer step (32B fit)
        vllm_server_host=args.vllm_server_host,
        vllm_server_port=args.vllm_server_port,
        vllm_server_timeout=args.vllm_server_timeout,
        remove_unused_columns=False,                       # keep ctx/q/gold_fol_* for our collator
        dataset_kwargs={"skip_prepare_dataset": True},     # don't tokenize a 'text' field; collator does it
    )
    collator = ProverQACollator(tok, max_length=args.max_prompt, reason_first=False,
                                student_thinking=args.student_thinking, teacher_thinking=args.teacher_thinking)
    collator.tier = args.tier                              # 1/2 = trace teacher; 3 = gold-FOL teacher
    collator.skeleton = args.skeleton                      # back-compat skeleton flag
    collator.hint = args.hint or ("skeleton" if args.skeleton else None)  # skeleton/vocab/contrastive (overrides tier-3 prompt)
    collator.hide_frac = args.hide_frac                    # skeleton+ (--hint partial): predicate-hide fraction
    collator.reinforce_gold = args.reinforce_gold          # ladder+reinforce: explicit gold block before the trace
    collator.teacher_max_length = args.teacher_max_prompt  # larger budget for trace-bearing teacher prompt (left-trunc)
    collator.off_policy_static = args.off_policy_static     # soft-SFT: emit static_completion_ids from full_text
    collator.max_completion = args.max_completion           # cap for the static trace tokens
    # For Gemma-4-31B multi-GPU ZeRO-3, extract the text-only Gemma4ForCausalLM (drop vision tower) so the
    # ZeRO-3 param-gather can't desync on the multimodal wrapper. Negligible for LoRA (q/k/v/o/gate/up/down).
    model_arg = args.model
    if args.untie_embeddings:
        from transformers import AutoModelForCausalLM, AutoConfig, Gemma4ForCausalLM
        _full = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        if type(_full).__name__ == "Gemma4ForCausalLM":
            model_arg = _full
        else:
            _tc = AutoConfig.from_pretrained(args.model).text_config; _tc.tie_word_embeddings = False
            _txt = Gemma4ForCausalLM(_tc).to(torch.bfloat16)
            lm = _full.model.language_model if hasattr(_full.model, "language_model") else _full.model
            _txt.model.load_state_dict(lm.state_dict(), strict=False); _txt.lm_head.load_state_dict(_full.lm_head.state_dict())
            del _full; model_arg = _txt
            print("[opsd] extracted text-only Gemma4ForCausalLM (Gemma-31B ZeRO-3 desync fix)")
    # Ministral-3 (mistral3 multimodal wrapper): trl.create_model_from_path defaults device_map="auto" which
    # is ILLEGAL in distributed (DDP/DeepSpeed) training, and AutoModelForCausalLM can't load Mistral3Config.
    # Load the wrapper explicitly (device_map=None -> CPU, accelerate moves it per-rank) by its architecture
    # class and pass the OBJECT so trl skips create_model_from_path. DDP replicates it; the frozen vision tower
    # carries no grad. Gated on model_type so the Qwen path is byte-identical.
    if isinstance(model_arg, str):
        import transformers as _tfm
        from transformers import AutoConfig as _AC
        _mcfg = _AC.from_pretrained(args.model)
        if getattr(_mcfg, "model_type", "") == "mistral3" and getattr(_mcfg, "architectures", None):
            _WC = getattr(_tfm, _mcfg.architectures[0], None)
            if _WC is not None:
                model_arg = _WC.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
                print(f"[opsd] loaded Ministral-3 student {_mcfg.architectures[0]} device_map=None (distributed-safe)")
    # OPD: separate served teacher. When --teacher-url set, fixed_teacher is irrelevant (teacher is the
    # served model, not the self-with-LoRA-disabled); the trainer forces the PG loss.
    trainer = OPSDTrainer(
        model=model_arg, args=cfg, train_dataset=ds, eval_dataset=None,
        processing_class=tok, peft_config=peft_cfg, data_collator=collator,
        fixed_teacher=True, jsd_token_clip=_JSD_CLIP,
        teacher_temperature=args.teacher_temperature,
        student_thinking=args.student_thinking, teacher_thinking=args.teacher_thinking,
        external_teacher_url=args.teacher_url, external_teacher_model=args.teacher_model,
        external_teacher_topk=args.teacher_topk,
        teacher_model_path=args.teacher_model_path,
    )
    trainer.off_policy_static = args.off_policy_static   # soft-SFT/hard-CE: bypass generation, use static trace tokens
    trainer.hard_ce = args.hard_ce                       # hard-CE: plain cross-entropy (true SFT via the proven forward)
    trainer.train()
    trainer.save_model(args.out)
    print(f"[opsd] saved adapter to {args.out}")


if __name__ == "__main__":
    main()
