# Verification and post-training

2026-12-24T01:18-05:00

The candidate pool contains 12288 of 12,288 requested generations. The worker is finished.

## Development pilot

On the first 96 ProofWriter development theories the untrained model gave 5 executable outputs. The 48-example format warm-up gave 95 correct answers and 90 exact normalized matches. After a further 32 paraphrased training worlds, the shared initialization answered 49/96 NatLang development questions correctly, with 2/96 exact matches. No pilot example is used for training.

## Selection on training worlds, seed 73

1284 of 1536 worlds have an eligible program. 953 contain at least two eligible programs with different fresh-entity behavior. Scores below refer to selected training examples only. QA selectors see a subset of reuse labels, so their training reuse scores are optimistic.

|Selection|Rule F1|Reuse|Changed (%)|Mean labels|
|---|---:|---:|---:|---:|
|Verdict|69.9|76.1|0.0|0.00|
|Balanced disagreement|78.8|78.0|47.4|1.33|
|Uniform probes|73.0|77.2|14.2|2.89|
|Random disagreement|78.3|78.4|47.0|1.49|
|Consensus|73.0|76.9|35.9|0.00|
|Active QA|73.3|83.8|44.9|1.15|
|Random QA|72.1|81.2|28.7|2.66|
|Oracle reranking|80.7|78.7|46.8|0.00|

Oracle reranking uses the entire reference signature. Its exhaustive cost is excluded from the label counter.

## Development

|Arm|Seeds|Valid|Answer|Rule F1|All probes|Reuse|Decided|Exact|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Shared model|1|77.5|48.8|63.8|17.5|59.6|42.1|0.4|
|Verdict|3|87.4|54.9|71.0|18.3|67.4|48.6|0.7|
|Balanced disagreement|3|87.4|56.4|73.5|20.8|67.8|49.1|0.7|
|Uniform probes|3|87.4|55.8|71.8|19.4|67.2|48.0|0.7|
|Random disagreement|3|87.2|56.9|72.4|20.4|67.7|49.0|0.8|
|Consensus|3|86.7|55.1|71.9|19.9|67.1|48.3|1.1|
|Active QA|3|88.2|57.6|72.4|19.3|68.7|50.2|0.6|
|Random QA|3|86.7|56.5|71.7|19.9|67.4|49.4|0.7|
|Gold supervision|3|95.1|90.6|93.9|88.2|91.5|87.8|68.9|

Balanced disagreement minus Verdict on rule_f1 is +2.57 points (paired 95% interval +0.95 to +4.27). Seed deltas +2.81, +1.39, +3.50.

Balanced disagreement minus Uniform probes on rule_f1 is +1.75 points (paired 95% interval +0.29 to +3.26). Seed deltas +1.40, +0.55, +3.30.

Balanced disagreement minus Random disagreement on rule_f1 is +1.09 points (paired 95% interval +0.11 to +2.13). Seed deltas +1.00, -0.10, +2.36.

## NatLang test

|Arm|Seeds|Valid|Answer|Rule F1|All probes|Reuse|Decided|Exact|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Shared model|1|77.6|54.6|63.5|21.0|62.6|48.1|5.6|
|Verdict|3|90.0|62.0|72.9|22.3|72.8|55.9|6.0|
|Balanced disagreement|3|89.5|61.8|73.6|23.2|73.0|56.3|6.3|
|Uniform probes|3|89.8|61.6|73.1|22.1|72.7|55.6|6.3|
|Random disagreement|3|88.9|61.4|73.1|23.4|72.4|55.8|6.5|
|Consensus|3|90.2|61.0|73.1|22.7|73.1|55.9|6.0|
|Active QA|3|89.9|63.1|73.3|22.7|73.8|57.8|6.3|
|Random QA|3|89.3|61.8|72.4|22.3|72.9|56.7|6.4|
|Gold supervision|3|96.7|88.1|91.5|72.3|92.2|87.3|60.2|

Balanced disagreement minus Verdict on rule_f1 is +0.71 points (paired 95% interval -0.25 to +1.67). Seed deltas +1.07, -0.00, +1.07.

Balanced disagreement minus Uniform probes on rule_f1 is +0.50 points (paired 95% interval -0.56 to +1.52). Seed deltas +1.62, -0.51, +0.39.

Balanced disagreement minus Random disagreement on rule_f1 is +0.49 points (paired 95% interval -0.30 to +1.28). Seed deltas +0.60, +0.61, +0.27.

## ProofWriter depth-5 test

|Arm|Seeds|Valid|Answer|Rule F1|All probes|Reuse|Decided|Exact|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Shared model|1|96.0|93.3|—|—|93.9|92.5|83.0|
|Verdict|3|96.8|94.2|—|—|94.2|92.7|77.4|
|Balanced disagreement|3|97.0|94.9|—|—|94.8|93.5|79.7|
|Uniform probes|3|96.6|94.1|—|—|94.2|92.8|77.6|
|Random disagreement|3|97.0|94.3|—|—|94.5|93.1|78.4|
|Consensus|3|96.8|94.4|—|—|94.4|93.0|78.2|
|Active QA|3|96.7|94.3|—|—|94.1|92.7|77.6|
|Random QA|3|96.6|94.2|—|—|94.3|93.0|78.1|
|Gold supervision|3|62.7|46.4|—|—|50.8|43.3|13.4|

Balanced disagreement minus Verdict on correct is +0.67 points (paired 95% interval +0.00 to +1.44). Seed deltas +0.00, +1.00, +1.00.

Balanced disagreement minus Uniform probes on correct is +0.78 points (paired 95% interval +0.22 to +1.56). Seed deltas +0.33, +0.67, +1.33.

Balanced disagreement minus Random disagreement on correct is +0.56 points (paired 95% interval +0.00 to +1.22). Seed deltas +0.33, +0.00, +1.33.

## ProntoQA test

|Arm|Seeds|Valid|Answer|Rule F1|All probes|Reuse|Decided|Exact|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Shared model|1|70.3|10.3|—|—|—|—|0.0|
|Verdict|3|78.1|10.0|—|—|—|—|0.0|
|Balanced disagreement|3|77.9|9.6|—|—|—|—|0.0|
|Uniform probes|3|77.0|10.3|—|—|—|—|0.0|
|Random disagreement|3|78.6|10.2|—|—|—|—|0.0|
|Consensus|3|79.3|10.8|—|—|—|—|0.0|
|Active QA|3|77.2|9.6|—|—|—|—|0.0|
|Random QA|3|77.0|9.6|—|—|—|—|0.0|
|Gold supervision|3|42.1|1.3|—|—|—|—|0.0|

Balanced disagreement minus Verdict on correct is -0.44 points (paired 95% interval -1.67 to +0.78). Seed deltas -1.33, -0.67, +0.67.

Balanced disagreement minus Uniform probes on correct is -0.78 points (paired 95% interval -2.11 to +0.44). Seed deltas -1.67, -0.67, +0.00.

Balanced disagreement minus Random disagreement on correct is -0.67 points (paired 95% interval -1.67 to +0.33). Seed deltas +0.33, -1.00, -1.33.

Scores are percentages. Intervals use 5,000 paired resamples of worlds after averaging matched seed differences. They condition on the shared sample pool and fitted models. One shared starting model is used for all arms. See protocol.md for the outcomes and paper/archive.md for the separate archived run analysis.
