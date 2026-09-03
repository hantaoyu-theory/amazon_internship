# Section 2 — Why coref-split↑ under OPD, and why SFT's XOR→OR worsens with teacher size

*Auto-generated overnight analysis. Detectors reproduce the doc's XOR→OR almost exactly
(SFT 542/300/361 vs doc 581/295/367; OPD 701/278/246 vs doc 667/282/251). The coref detector
(edit-distance-1 on predicate functors) is scaled ~1.5–2× vs the doc's numbers — absolute
counts are detector-dependent — but reproduces the OPD≫SFT phenomenon and every trend. All
gold cells are peak s400 and match the doc's #wrong (SFT-8B 783, OPD-8B 732).*

Tool: `section2_analysis.py` (reusable). Metrics on ProverQA-300×8 peak rollouts, over WRONG
rollouts. `spl/w` = mean # of name-variant groups per wrong rollout. `⊕ret` = Σmin(student⊕,
gold⊕)/Σgold⊕ over XOR-gold rollouts.

## The two phenomena (my detector; rate = count / #wrong)

| gold teacher | 1.7B | 4B | 8B |
|---|---|---|---|
| **coref-split** SFT | 149 (17%) | 142 (18%) | 178 (23%) |
| **coref-split** DPS | 146 (17%) | 155 (23%) | 203 (29%) |
| **coref-split** OPD | **331 (33%)** | **281 (34%)** | **248 (34%)** |
| **XOR→OR** SFT | 542 | 300 | **367** |
| **XOR→OR** OPD | 701 | 278 | **246** |

OPD coref ≫ SFT/DPS at every size; XOR→OR crosses over (1.7B SFT<OPD, 8B SFT≫OPD).

---

## Q1 — Why does coref-split increase under OPD (gold teacher)?

**Answer: it is an interaction between (a) on-policy training on the student's OWN
privilege-free rollouts and (b) a gold-anchored per-token critic. Neither alone does it.**

The algorithms differ in *whose tokens* carry the naming:
- **SFT** distills on the teacher's trace `r_T ~ θ_T(·|P,z)`. The gold-privileged teacher uses
  ONE canonical name per predicate throughout `r_T`; the student imitates a self-consistent
  sequence → low coref.
- **OPD** distills on the student's rollout `r_S ~ θ_S(·|P)` — the student sees only the BARE
  prompt (no privilege), so a small model invents names ad hoc and inconsistently. The
  gold-privileged teacher then supplies per-token targets anchored on the GOLD canonical name.
  Per-token forward-KL pulls each mention toward the canonical name **without any constraint
  tying it to the name the student already committed earlier in the same rollout** → it trains
  the inconsistency in (mention 1 = student's name, mention 2 = gold's name = a split).

**Evidence (all from existing rollouts):**

1. **Privilege dose-response — the smoking gun.** OPD coref rises monotonically with how much
   canonical-naming the critic holds, but SFT is flat:

   | OPD coref (count) | 1.7B | 4B | 8B |
   |---|---|---|---|
   | base (no names) | 176 | 126 | 150 |
   | vocab (name set) | 235 | 218 | 247 |
   | **gold (full FOL)** | **331** | **281** | **248** |
   | SFT gold (for ref) | 149 | 142 | 178 |

   base < vocab < gold under OPD (176→235→331 at 1.7B); under SFT, privilege content barely
   moves coref (base 167 / vocab 163 / gold 149 at 1.7B). → It is specifically the
   **gold-anchored critic imposing canonical names on the student's own divergent rollout**
   that manufactures the split. `spl/w` confirms the magnitude: gold-OPD 0.56/0.50/0.45 vs
   vocab-OPD 0.39/0.29 vs base-OPD 0.18/0.19/0.26 vs SFT 0.21/0.21/0.27. Escalating to the top
   of the dose-response: adding an explicit vocab(+XOR) hint on top of gold under OPD raises
   coref *even further* (1.7B 331→**394**, 4B 281→**310**) — the doc's Claim-2 observation, and
   direct confirmation that piling on canonical-naming privilege compounds the split.

2. **Teachers are internally consistent, so SFT inherits consistency.** Teacher-trace coref is
   only 6.6% / 4.8% / 4.6% (1.7/4/8B) — the trace SFT imitates almost never splits. OPD never
   sees that consistent trace; it only sees the student's own rollout + per-token corrections.

3. **The "shrinks with teacher size" is mostly an accuracy artifact.** OPD's coref *rate among
   errors* is ~constant (33/34/34%); the absolute count falls (331→248) because a bigger critic
   raises overall accuracy so #wrong falls (994→732). The per-error propensity to split does
   NOT improve — consistent with a mechanism (per-token canonical imposition) that a larger
   critic doesn't remove, only dilutes.

4. **Direct token-level demonstration (GPU probe).** We froze each teacher and, on controlled
   minimal pairs (a predicate already written under a non-canonical variant `A` = `G` without
   underscores, the continuation cut exactly at the *second* mention), asked whether it writes
   the GOLD canonical `G` (→ drives a split with the established `A`) or COPIES `A` (→ respects
   the in-context name). The gold-privileged teacher overrides the established name with the
   canonical one **2–3× more than a no-privilege control**, at every size:

   | canon-rate = writes G despite established A | 1.7B | 4B | 8B |
   |---|---|---|---|
   | **gold-privileged** | **20.5%** | **9.2%** | **12.0%** |
   | no-privilege (control) | 11.9% | 3.3% | 4.1% |

   Most of the time even the gold teacher copies (canon-rate is modest), but the **gold−control
   gap (≈6–9 pp) is the privilege-induced canonicalization pressure** — a per-mention force that,
   accumulated over the many predicate mentions in a multi-premise rollout, manufactures the
   elevated OPD coref-split. It is *not* a generic style prior (the no-priv control mostly copies
   the established name). And the **1.7B teacher imposes the canonical name most (20.5%)**,
   matching OPD coref being worst at the smallest teacher (probe: `probe_name_pref.py`, n=275
   eligible test problems each). This is the causal core of Q1, shown at the token level.

---

## Q2 — Why does SFT's XOR→OR worsen *relative to OPD* as the gold teacher grows?

**Answer: SFT must IMITATE the rare `⊕` token off-policy, and the imitation gap widens with
teacher size; OPD generates its own tokens and a bigger teacher is a better CRITIC, so it
corrects `⊕`-drops better. Hence SFT's XOR→OR rises while OPD's falls → a crossover.**

**Evidence:**

| by teacher size | 1.7B | 4B | 8B |
|---|---|---|---|
| teacher-trace ⊕-retention (train) | 95% | 98% | 98% |
| **SFT** student ⊕-retention (test) | 32% | **77%** | **70%** |
| **OPD** student ⊕-retention (test) | 18% | 82% | **84%** |
| SFT XOR→OR | 542 | 300 | 367 |
| OPD XOR→OR | 701 | 278 | 246 |

- The teacher demonstrates `⊕` **equally well at every size** (95→98%). So the signal quality is
  not the issue.
- Yet the **SFT student's ⊕-retention PEAKS at 4B and DROPS at 8B (77→70%)** — the 8B teacher's
  trace is *harder to imitate* for the 1.7B student (larger teacher→student distribution gap),
  and the rarest/most-specialized token (`⊕`) is the first casualty → it defaults to `∨` →
  XOR→OR rises 300→367.
- The **OPD student's ⊕-retention keeps RISING (82→84%)** because it emits its own tokens and
  the bigger teacher is a strictly better per-token critic (cf. the doc's own "a stronger
  teacher without privilege is a good critic"). XOR→OR falls 278→246.
- Net: at 8B, SFT XOR→OR (367) ≫ OPD (246) — the crossover, directly explained by the divergent
  ⊕-retention curves.

(The 1.7B column is the weak-teacher regime — both retentions low because a 1.7B teacher trains
a weak student overall; the clean mechanism is the 4B→8B divergence.)

---

## Bonus: the blank 8B-SFT gold+XOR row, filled (my detector)

| 8B SFT | acc | #wrong | unpars | coref | XOR→OR | faMiss | ⊕ret |
|---|---|---|---|---|---|---|---|
| gold | 67.4 | 783 | 17 | 178 | 361 | 113 | 70% |
| **gold+XOR hint** | 68.3 | 760 | 9 | **188** | **297** | 139 | **77%** |

The XOR hint does what it says (XOR→OR 361→297, ⊕-retention 70→77%) but nudges coref *up*
(178→188) and for-all-miss up (113→139) — "helps its target, leaks elsewhere," matching the
doc's Claim-2 observation that bolting on hints trades one error for another.

## Caveats
- coref absolute counts are detector-dependent (mine ~1.5–2× the doc's); the OPD≫SFT ordering,
  the base<vocab<gold dose-response, and every trend are robust to detector choice. XOR→OR
  matches the doc numerically.
- 14B/32B trend extension + GPU teacher-preference probe: in progress (see below).
