# Archived run analysis

Instruction minus gold in percentage points. The middle columns count problems solved at least once, by all four draws without replacement, and by all eight draws, respectively. The last column isolates the contribution of problems with four through seven successes to the four-draw difference. The two rightmost columns add to the four-draw difference up to rounding.

|Teacher|Source → target|Mean|≥1/8|All 4|8/8|Partial contribution|
|---|---|---:|---:|---:|---:|---:|
|Q4|ProverQA → ProofWriter|+3.0|+1.0|+4.0|+6.7|-2.7|
|Q4|ProofWriter → ProverQA|+13.8|+5.0|+15.5|+15.0|+0.5|
|Q4|ProntoQA → ProverQA|+10.7|+8.0|+11.9|+12.0|-0.1|
|Q8|ProverQA → ProofWriter|-3.9|+1.3|-6.1|-3.7|-2.5|
|Q8|ProofWriter → ProverQA|+13.6|+6.7|+16.5|+15.7|+0.8|
|Q8|ProntoQA → ProverQA|+6.6|+3.0|+8.1|+7.0|+1.1|
|O32|ProverQA → ProofWriter|+5.7|-0.7|+15.6|+23.0|-7.4|
|O32|ProofWriter → ProverQA|+8.5|+1.3|+18.1|+20.7|-2.5|

Recomputed from the c_i counts in the archived errorbars directory at b075ab6. These are separate rescoring runs. Their values can differ from the published tables. There are no stable cross-run problem identifiers in those files, so these comparisons use marginal distributions only. They cannot establish which specific problems changed or whether a correct translation is faithful. See archive.csv for all in-domain and transfer results.
