# Gold formalizations and verdict supervision

[Reproduce the experiments](REPRODUCE.md) · [Training protocol](supervision/SUBSTITUTION_FIXED.md) · [Data](data/README.md) · [39 endpoints](runs/substitution_fixed/PROGRESS.md) · [Summary CSV](runs/substitution_fixed/summary.csv) · [Per-question scores](runs/substitution_fixed/translations.csv)

We study how many additional verdict labels let an SFT model trained on fewer gold translations reach a larger SFT baseline. Each row uses a fixed SFT compute budget. Every GRPO continuation spends the same additional budget, up to the tolerances in the protocol. Compare the two evaluation metrics independently on the same 150 ProverQA development questions.

| Seed 73 SFT reference | Verdict accuracy | Strict English faithfulness |
|---|---|---|
| 128 gold | [Accuracy plot](runs/substitution_fixed/accuracy_128.png) | [Faithfulness plot](runs/substitution_fixed/faithfulness_128.png) |
| 256 gold | [Accuracy plot](runs/substitution_fixed/accuracy_256.png) | [Faithfulness plot](runs/substitution_fixed/faithfulness_256.png) |
| 512 gold | [Accuracy plot](runs/substitution_fixed/accuracy_512.png) | [Faithfulness plot](runs/substitution_fixed/faithfulness_512.png) |

[Results and interpretation](paper/faithfulness/SUBSTITUTION_FIXED.md) · [Review rubric](paper/curves/faithfulness_512.md) · [Intermediate scores](runs/substitution_fixed/ACCURACY.md) · [Run-level audit](runs/substitution_fixed/training.csv) · [Compressed raw records](bundles/)

The 21 main runs and 18 repeats have verdict accuracy. English review is complete for 37 endpoints. Two seed-293 repeats have 49 pending translations in total. The six exploratory configurations in `followup.json` are unrun. All figures and scores refer to stored runs.

Run `python3 release.py verify` here to check the saved results without a GPU. Use `python3 release.py prepare "$HOME/proverqa-replay"` before retraining. [The agent instructions](../AGENTS.md) and [W&B export guide](REPRODUCE.md#weights--biases) cover the handoff.

## Earlier research archive

The remaining notes document the preceding studies. Dates and worker status refer to the original research workspace.

Start with [the archived status](STATUS.md), [study protocol](protocol.md), [research log](RESEARCH_LOG.md), [archived comparisons](paper/archive.md) and [working paper](paper/revision/draft.pdf). The original study is [Yu et al.](https://arxiv.org/abs/2609.32201v2).

## FOL and verdict supervision study

The [compute allocation study](paper/faithfulness/SWEEP.md) compares switching to binary GRPO after one through six SFT epochs with spending the full budget on SFT. See the [scores](runs/clean192/s73/sweep/allocation.png), [training signal by dataset](runs/clean192/s73/sweep/signal.png) and [translation reader](runs/clean192/s73/sweep/review.html).

The [192-question comparison and checkpoint audit](paper/faithfulness/VERIFY_CLEAN.md) tests continued SFT and SFT + GRPO using the same gold formulas and matched model FLOPs. See the [cleaned data](data/autoformalization-clean-names.zip), [naming rules](supervision/CLEAN.md) and [side-by-side development outputs](runs/clean192/s73/verification/review.html).

See the [three-dataset protocol](supervision/README.md), [label counts and hashes](supervision/manifest.json), and [independent audit](supervision/audit.json). The local [data and code archive](data/autoformalization-labels.zip) can be rebuilt with `python -m supervision.package` after generating and auditing the reference files. This study uses only ProverQA, ProofWriter depth 5 and ProntoQA. The main comparison samples one question per context. Its adapters and samples are under `runs/fol/`. Earlier NatLang experiments are archived separately.

## Reproducing the earlier study

This machine uses Python 3.13.13, PyTorch 2.11.0+cu130, driver 595.84 and one RTX PRO 6000 Blackwell Max-Q. The venv inherits the local Miniconda torch build. Use requirements.txt and revisions.json for dependencies and immutable public dataset/model versions. The steps below describe a fresh workspace. Do not launch while the worker is active.

1. Download weights via `python fetch_model.py Qwen/Qwen3-1.7B` and data via `python fetch_data.py --legacy`. Prepare with `python prepare.py && python extra.py && python check.py`. Structured representations come from hitachi-nlp/proofwriter_processed_OWA and ProntoQA comes from extraordinarylab/pronto-qa. Other downloads are held for potential extensions.
2. Run `source env.sh`. Pilot generation uses `python generate.py --ds dev --n 96 --batch 48 --out runs/pilot.jsonl`. The shared warm-up uses `python fit.py`, then `python generate.py --ds dev --n 96 --batch 96 --ad runs/warm --out runs/warm.dev.jsonl`. Optional `bash calibrate.sh` runs the NatLang transfer and shorter warm-up controls. Run `bash common.sh` once for the anchor and training pool. The model uses BF16 and low-rank adapters on attention and MLP projections. All runs are local. CUDA randomness may affect exact generations. Archive the JSONL files to reproduce selection on the exact same strings.
3. Run `bash launch.sh` once for the sequential fixed experiment. The date limit in pipeline.py bounds this workspace's three-day research window. Change it for future reproduction. Inspect raw generations in runs/, metrics in *.metrics.json, seed-specific training sets and selected label indices in runs/select*/ and training logs in logs/. Each seed affects tie breaks, training order and LoRA initialization, not the initial shared candidate pool. Sample counts, seeds and hyperparameters are in plan.json and each recipe.json. No experiment writes to the source checkout.
4. Run `python summarize.py` to regenerate results. The archive symlink points to the original project in this repository. The source for arXiv v2 is in paper/original. Run `python archived.py`, `bash tools/install.sh` for checksum-verified Tectonic and `python build_paper.py` for the revised PDF.
