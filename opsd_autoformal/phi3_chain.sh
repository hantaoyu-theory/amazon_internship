#!/bin/bash
# Auto-continue the Phi-3 ProverQA sweep after the running `gold` run (PID 3491724) exits:
# base (the Delta baseline) then the 5 instruction privileges, both teachers (medium+mini), CD+OPCD.
# Each `run_iclr_phi3.sh <priv>` does gen -> 4 cells (2 teachers x 2 methods) -> eval -> ingest.
cd /home/ubuntu/hantaoyu/opsd_autoformal
export AWS_REGION=eu-south-1
GOLDPID=3491724
echo "[chain] waiting for gold run (pid $GOLDPID) to finish $(date +%H:%M:%S)" >> logs/phi3_chain.log
while kill -0 "$GOLDPID" 2>/dev/null; do sleep 120; done
echo "[chain] gold done; starting base + instructions $(date +%H:%M:%S)" >> logs/phi3_chain.log
for P in base base_syntax base_xor base_fadrop base_fascope base_coref; do
  echo "[chain] === $P START $(date +%H:%M:%S) ===" >> logs/phi3_chain.log
  bash run_iclr_phi3.sh "$P" >> "logs/phi3_${P}.log" 2>&1
  echo "[chain] === $P DONE (rc=$?) $(date +%H:%M:%S) ===" >> logs/phi3_chain.log
done
echo "[chain] ALL PRIVILEGES DONE $(date +%H:%M:%S)" >> logs/phi3_chain.log
