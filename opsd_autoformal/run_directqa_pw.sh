#!/bin/bash
# ============================================================================================
# DIRECT-QA (answer the verdict DIRECTLY — NO FOL, NO z3/Vampire) — ProofWriter table.  RUN ON inst3.
#   ./run_directqa_pw.sh
#
# Identical to run_directqa_pq.sh but IN-DOMAIN on ProofWriter (reuses run_iclr_table_pw.sh verbatim).
# Three env switches only (DIRECTQA=1 + separate registry + separate local dirs); every protocol
# constant is inherited from run_iclr_table_pw.sh so it cannot drift from the FOL ProofWriter run.
# OOD flip = ProverQA-300 + FOLIO-203 (both scored by verdict match under DIRECTQA).
#
# Sweep: teachers {1.7b self, 4b, 8b, 14b} x privileges {gold, base} x methods {sft, ladder, opd} = 24
# cells (run_iclr_table_pw.sh takes ONE teacher and iterates the 2 privileges x 3 methods internally).
# Resumable. base x 1.7b-self gets the scorer-temperature offset automatically.
# ============================================================================================
set -u
cd "$(dirname "$0")"
export DIRECTQA=1
export ICLR_REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proofwriter_directqa
export ICLR_CKROOT=/opt/dlami/nvme/ckpt_dqa_pw
export ICLR_AB=results/dqa_pw
export ICLR_METHODS="${ICLR_METHODS:-sft opd}"          # ladder dropped (out of scope)
echo "############ DIRECT-QA ProofWriter sweep  methods={$ICLR_METHODS} $(date +%H:%M:%S) ############"
for T in ${DQA_TEACHERS:-1.7b 4b 8b}; do                # 14b dropped (out of scope) -> 12 cells
  echo "########## teacher=$T $(date +%H:%M:%S) ##########"
  ./run_iclr_table_pw.sh "$T" || echo "  [teacher $T returned nonzero]"
done
echo "############ DIRECT-QA ProofWriter sweep COMPLETE $(date +%H:%M:%S) ############"
