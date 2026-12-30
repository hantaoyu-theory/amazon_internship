# Data versions and splits

Use [proverqa_release_v1/train](proverqa_release_v1/train/) for the fixed-budget SFT and GRPO study. This screened release has **4,325 questions**. It includes corrections made after the blind review. The ordered study IDs live in the designs for [seed 73](../runs/substitution_fixed/s73/design.json), [seed 137](../runs/substitution_fixed/s137/design.json) and [seed 293](../runs/substitution_fixed/s293/design.json).

| File | Role |
|---|---|
| [prompts.jsonl](proverqa_release_v1/train/prompts.jsonl) | English contexts and questions |
| [fol.jsonl](proverqa_release_v1/train/fol.jsonl) | Gold premises and conclusion for SFT |
| [verdicts.jsonl](proverqa_release_v1/train/verdicts.jsonl) | Supplied True, False or Unknown targets for GRPO |
| [audit.jsonl](proverqa_release_v1/train/audit.jsonl) | Screening and analysis metadata |
| [Frozen dev prompts](supervision_baseverb_v2/proverqa/dev/prompts.jsonl) | Original split, 50 questions per difficulty |
| [Development labels and checks](proverqa_expanded_v1/dev/) | Source answers and rechecked FOL for evaluation |
| [Test](proverqa_expanded_v1/test/) | 300 held-out examples excluded from training and selection |

Join views by `id`. The screened questions come from 1,050 training examples in the original difficulty files and 5,000 additional English examples. The latter received reconstructed FOL. See the [data report](../supervision/PROVERQA_EXPANDED.md), [exclusions](proverqa_release_v1/excluded.jsonl), [errata](proverqa_release_v1/errata.jsonl) and [audit](proverqa_release_v1/blind_review.jsonl). Screening used reference information, including solver agreement. The GRPO update itself consumes only prompts and verdicts.

## Other versions

- [proverqa-expanded.zip](proverqa-expanded.zip) includes the full 6,500-question bank and the screened release under `screened/train/`. The frozen bank includes disputed annotations.
- [autoformalization-clean-names.zip](autoformalization-clean-names.zip) includes the earlier three-dataset name-normalized release for ProverQA, ProofWriter and ProntoQA. [Naming rules](../supervision/CLEAN.md) describe those changes.
- [autoformalization-labels.zip](autoformalization-labels.zip) preserves the earlier three-dataset labels.
- The original inputs are under [pq](pq/), [pw](pw/), [pw2](pw2/), [pt](pt/) and [nl](nl/). See the [download script](../fetch_data.py) and [pinned upstream revisions](../revisions.json). The underlying datasets retain their source terms.

Run `python3 release.py restore curated datasets` from `verifier_lab/` to unpack the other historical data paths. For the full inventory and research logs use `python3 release.py restore all`. The fixed-budget training files are already present.
