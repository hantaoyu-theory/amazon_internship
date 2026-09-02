#!/bin/bash
# ============================================================================================
# DIRECT-QA (answer the verdict DIRECTLY — NO FOL, NO z3/Vampire) — ProverQA table.  RUN ON inst2.
#   ./run_directqa_pq.sh
#
# Reuses run_iclr_table.sh VERBATIM so the protocol CANNOT drift from the autoformalization run:
# 8192 budget everywhere, temp 0.7 gen+rollout, temp 0.7 x 8-sample eval, 400 steps save-50, LoRA
# r64/a128 all-linear, forward-KL beta 0, clip OFF, ALL 1200 train rows (--no-gold-filter), BARE_STMT=1,
# student = base Qwen3-1.7B. The ONLY differences are three env switches:
#   DIRECTQA=1      gen/collator/eval build the VERDICT task (directqa.py); accept = verdict string match,
#                   NO solver. gold privilege = teacher is shown the correct VERDICT (rationalizes to it);
#                   base = teacher sees the same premises+statement as the student.
#   ICLR_REG        separate registry (qwen3_proverqa_directqa) so nothing collides with the FOL run.
#   ICLR_CKROOT/AB  separate local ckpt + results dirs.
#
# Sweep: teachers {1.7b self, 4b, 8b, 14b} x privileges {gold, base} x methods {sft, ladder, opd} = 24
# cells. Resumable (a cell already in the registry is skipped). Peak-select by VERDICT accuracy; OOD flip
# = ProofWriter-300 + FOLIO-203 (both scored by verdict match under DIRECTQA). base x 1.7b-self gets the
# scorer-temperature offset automatically (run_iclr_table.sh already handles that degenerate corner).
# ============================================================================================
set -u
cd "$(dirname "$0")"
export DIRECTQA=1
export ICLR_REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_directqa
export ICLR_CKROOT=/opt/dlami/nvme/ckpt_dqa_pq
export ICLR_AB=results/dqa_pq
export ICLR_TEACHERS="${ICLR_TEACHERS:-1.7b 4b 8b}"    # 14b dropped (out of scope)
export ICLR_METHODS="${ICLR_METHODS:-sft opd}"          # ladder dropped (out of scope) -> 12 cells
echo "############ DIRECT-QA ProverQA sweep  teachers={$ICLR_TEACHERS} methods={$ICLR_METHODS} $(date +%H:%M:%S) ############"
for PRIV in gold base; do
  echo "########## privilege=$PRIV $(date +%H:%M:%S) ##########"
  ./run_iclr_table.sh "$PRIV" || echo "  [privilege $PRIV returned nonzero]"
done
echo "############ DIRECT-QA ProverQA sweep COMPLETE $(date +%H:%M:%S) ############"
