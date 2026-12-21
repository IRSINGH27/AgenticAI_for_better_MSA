# Pipeline stats — slide sheet

Presentation layer for both agents. Every number is checked against the
artefacts; the exhaustive source is [BENCHMARK_STATS.md](BENCHMARK_STATS.md),
methods and narrative live in [PIPELINE_REPORT.md](PIPELINE_REPORT.md).

---

## Agent A — aligner-chooser (frozen, tag `agent-a-frozen`)

Runtime uses only observables (gap, identity, conservation, Hill features)
mapped through `knowledge/bali_policy.json`. SP/TC are training-time only.

### A1. Train / dev / test

| split | n | policy SP | `mafft --auto` | MUSCLE | Δ vs auto | used for |
|---|---|---|---|---|---|---|
| TRAIN | 233 | 0.8861 | 0.8705 | 0.8865 | +0.0156 | class table + decision trees |
| DEV | 77 | 0.8788 | 0.8458 | 0.8787 | +0.0330 | fitting the thresholds (coordinate search) |
| **TEST** (scored once) | 76 | **0.9040** | 0.8956 | — | **+0.0084** | nothing — never fitted |

- TRAIN / DEV rows = sweep replay of the learned thresholds (one-shot
  simulation). DEV is where the thresholds were fitted → optimistic.
- TEST row = the real runtime loop, measured on unseen cases.

### A2. Held-out TEST set — the headline numbers

| metric | policy | `mafft --auto` | what it means |
|---|---|---|---|
| **SP** | **0.9040** | 0.8956 | Sum-of-Pairs: fraction of reference residue pairs that end up in the same column. 1.0 = perfect. |
| **TC** | **0.6452** | 0.6180 | Total Column: fraction of reference columns reproduced exactly (stricter than SP). 1.0 = perfect. |
| **Δ SP** | **+0.0084** | — | policy minus baseline: the gain the chooser buys. |
| W / T / L | 40 / 8 / 28 | — | cases won / tied / lost vs the baseline. |
| steps | 1.92 | 1.00 | aligner decisions per case (probe → select → accept). |
| runtime | 19.4 s | 1.7 s | wall time per case (probe costs the extra time). |
| oracle | 0.9141 | — | best achievable SP if the right tool were always picked. |
| **regret** | **0.0102** | — | oracle − policy: how much SP is still left on the table. |

### A3. Per-class Δ SP (TEST, vs `mafft --auto`)

| ref11 | ref12 | ref20 | ref30 | ref40 | ref50 |
|---|---|---|---|---|---|
| +0.0435 | +0.0001 | +0.0073 | **−0.0104** | −0.0037 | +0.0110 |

BAliBASE reference classes: ref11 = equidistant, ref12 = non-homologous,
ref20 = similar, ref30 = divergent, ref40 = extreme, ref50 = long
(homologous families of increasing difficulty).

### A4. Overfitting audit (TRAIN + DEV only)

| check | result |
|---|---|
| test cases inside the supervision data | **0 / 76** |
| 5-fold CV of threshold selection: in-sample vs held-out | 0.8847 vs 0.8845 → **gap +0.0001** |
| out-of-sample mode comparison (SP) | thresholds 0.8845 · class 0.8840 · tree 0.8802 · always-muscle 0.8846 |
| external SABRE cross-check (test-only, 40 cases) | **the decision engine: SP 0.7472 / TC 0.5605 @ 190 s** — the best of the four arms (mafft 0.7356, muscle 0.7401, the policy alone 0.7465) and **+0.096 SP over the previous LLM loop** (0.6513, it trimmed and collapsed); it agreed with the policy on 39/40 cases and improved 1; 0 fallbacks, 40/40 trees, and the shipped KB was untouched (2 780 → 2 780) |

### A5. Measured action vocabulary (TRAIN + DEV SP, all 11 actions)

| muscle:align | muscle:super5 | mafft `--auto` +pen | mafft `--auto` | mafft `--globalpair` +pen | mafft `--globalpair` | mafft `--localpair` +pen | mafft `--localpair` | mafft `--genafpair` +pen | mafft `--genafpair` | mafft `--retree 1` |
|---|---|---|---|---|---|---|---|---|---|---|
| **0.8846** | 0.8681 | 0.8672 | 0.8643 | 0.8563 | 0.8547 | 0.8434 | 0.8431 | 0.8288 | 0.8287 | 0.8070 |

`+pen` = MAFFT with the padding strategy flag. `mafft --retree 1` is the
rejected action (runner downgrades it).

---

## Agent B — trimmer (tree-based, never touches BAliBASE)

Data: Open_Orthobench real trees, **60 families × 6 replicates = 360 records**,
13 candidate trims each. Unit of analysis = **family** (replicates clustered).

### B1. Train / dev / test — Δ split recovery per candidate

Δ split recovery = change in the fraction of the generating tree's splits
recovered when the trim is applied vs when it is not (family-level mean).
**Negative = the trim damaged the tree.** Labels = better / similar / worse.

| candidate | TRAIN (39 fam) | DEV (14 fam) | TEST (7 fam, scored once) |
|---|---|---|---|
| `trimal_gappyout` | −0.0151 · 73/36/125 | −0.0051 · 36/12/36 | −0.0108 · 14/9/19 |
| `trimal_automated1` | −0.0463 · 61/21/152 | −0.0415 · 28/12/44 | −0.0479 · 7/4/31 |
| `bmge_default` | −0.0651 · 40/42/152 | −0.0753 · 24/9/51 | −0.0957 · 7/5/30 |
| 9 × `esm_trim_*` | ±0.0000 · ~0/360/~0 | ±0.0000 | +0.0000 |
| **learned selection** | — | — | trimmed 24/504 rows (5 %), Δrec **−0.0087** |

Used for: TRAIN fits the outcome models **and** the thresholds τ ·
DEV chooses the driving signal (`d_recovery`) · TEST labels are generated
only **after** the model is frozen, then scored once.

The negative effect is **stable across train/dev/test** → a powered negative
result, not noise.

### B2. TRAIN set — every candidate vs `none` (360 records)

| action | recovery | nRF | composite | dlnl/site | % cols cut | better/similar/worse |
|---|---|---|---|---|---|---|
| `none` (baseline) | 0.7280 | 0.5093 | 0.4220 | 0.0 | 0 % | — |
| `trimal_gappyout` | 0.7157 | 0.5291 | 0.4390 | −17.74 | 66 % | 123 / 57 / 180 |
| `trimal_automated1` | 0.6826 | 0.5893 | 0.4898 | −13.28 | 72 % | 96 / 37 / 227 |
| `bmge_default` | 0.6569 | 0.6289 | 0.5228 | −14.30 | 74 % | 71 / 56 / 233 |
| 9 × `esm_trim_*` | ≈0.728 | ≈0.509 | ≈0.422 | 0.0 | 0 % | ≈0 / 360 / ≈0 |
| oracle (per-case best) | 0.7578 | 0.4560 | 0.3793 | −7.32 | 37 % | — |

### B3. TEST set — every candidate vs `none` (7 families, scored once)

| action | Δ recovery | 95 % CI (cluster bootstrap) | Wilcoxon p |
|---|---|---|---|
| `bmge_default` | −0.0957 | [−0.1622, −0.0436] | 0.016 |
| `trimal_automated1` | −0.0479 | [−0.0673, −0.0283] | 0.016 |
| `trimal_gappyout` | −0.0108 | [−0.0250, +0.0001] | 0.156 |
| 9 × `esm_trim_*` | +0.0000 | [0, 0] | — |

### B4. TRAIN set — inferential statistics (Δ split recovery vs `none`, Holm-corrected)

| candidate | Δ recovery | 95 % CI | p (Holm) | rank-biserial |
|---|---|---|---|---|
| `bmge_default` | −0.0711 | [−0.0944, −0.0491] | 3.8e-07 | −0.812 |
| `trimal_automated1` | −0.0454 | [−0.0602, −0.0305] | 1.0e-06 | −0.757 |
| `trimal_gappyout` | −0.0123 | [−0.0190, −0.0058] | 9.5e-04 | −0.507 |
| 9 × `esm_trim_*` | ±0.0000 | [0, 0] | — | — |

### B5. The learned rule

| setting | value |
|---|---|
| nested CV trim rate | **2.1 %** of rows |
| nested CV Δ recovery | −0.0153 [−0.0228, −0.0057] |
| held-out test trim rate | **5 %** (24/504 rows, all `esm_trim_g50_q40`, 1/7 families) |
| held-out test Δ recovery | −0.0087 |
| oracle headroom | **+0.0299** — real, but unpredictable (dev AUC 0.53) |
| MDD @ 95 % power (7 families) | 0.0536 |

**Verdict: on this data, do not trim.** The policy answers *none*.

### B5b. The gap fraction is NOT a quality criterion

On the 310 BAliBASE cases the lowest-gap alignment **is** the best one in
**3 %** of cases; choosing by the gap costs **+0.152 SP** (0.7284 vs 0.8806),
and the best alignment has ~**9×** the gap of the worst-looking one (0.385 vs
0.044). Trimming removes the gap columns *and* the signal in them.

→ No slide may say "lower gap = better alignment", and no component may pick
an alignment by the gap. The arbiter is the learned policy (`04_models`).
Source: `src/benchmark/gap_vs_sp.py` → `reports/gap_vs_sp.md`.

### B6. Metric set

| column | definition | direction | role |
|---|---|---|---|
| split recovery | fraction of the generating tree's splits recovered | 1 = identical tree | headline outcome |
| nRF | RF distance / (n−3) | 0 = same topology | composite input, weight 0.8 |
| d_mantel | 1 − Pearson r of the two trees' **patristic** distance matrices | 0 = same distances | composite input, weight 0.2 |
| **composite** | `0.8·nRF + 0.2·d_mantel/2` (d_mantel = 1 − r ∈ [0,2]) | 0 = perfect, always ≤ 1 | decides better/similar/worse |
| ARI | chance-corrected bipartition overlap | 1 = identical | reported |
| dlnl/site | lnL(generating tree \| alignment) − lnL(… \| `none`), per site | > 0 = signal preserved | **reported only** |
| deleted-column lnL | lnL(all cols) − lnL(retained cols) | negative = it deleted well-fitting columns | diagnostic |

### B7. Composite weight sweep (why 0.8)

| form | w | AUC vs tree outcome | lnL-verdict agreement | max composite |
|---|---|---|---|---|
| geo (old) | 0.50 | 0.7468 | 92.1 % | 0.902 |
| sum | 0.60 | 0.9262 | 92.2 % | 0.926 |
| **sum (chosen)** | **0.80** | **0.9316** | 92.2 % | 0.963 |
| sum | 1.00 (pure nRF) | 0.9480 | **86.6 %** | 1.000 |

0.80 is the plateau (0.85–0.95 all give 0.9316); pure nRF scores higher on
AUC but **disagrees with the likelihood verdict in 13 % of cases**, which is
why the composite keeps a 0.2 distance term. The sum form is bounded ≤ 1 and
hits 0 only when both components are 0.

### B8. Can it trim without a tree? (the proxy validation)

A new MSA has **no generating tree**, so nothing about it can be labelled at
runtime. Six tree-free rules were tested on the DEV families (a rule that trims
nothing scores 0.0; the oracle needs the tree):

| rule | dev Δ split recovery | 95 % CI | AUC |
|---|---|---|---|
| max self-consistency / max support retention | −0.0038 / −0.0013 | straddles 0 | — |
| min seed spread (3 seeds) | −0.0321 | [−0.0659, −0.0005] | — |
| max fixed-topology lnL under the untrimmed tree | −0.0437 | [−0.0804, −0.0056] | — |
| shipped model (13 observables) | −0.0182 | [−0.0401, 0.0031] | 0.6039 |
| proxy-augmented model (+7 proxies) | −0.0092 | [−0.0242, 0.0055] | **0.6883** |
| **per-case ORACLE** | **+0.0354** | **[+0.0212, +0.0543]** | — |

**Verdict: NO-GO** — no tree-free signal beats "do not trim". Trimming is
learnable only with tree supervision, so a new MSA gets `none` **by design**.

### B9. Is it the trimmers, or Agent A's alignment?

Same 53 families × 2 replicates, same trees — only the trimmed alignment
differs:

| candidate | arm 1: Agent A's alignment | arm 2: the true simulated MSA |
|---|---|---|
| `bmge_default` | −0.0662 | **−0.1245** |
| `trimal_automated1` | −0.0482 | **−0.0797** |
| `trimal_gappyout` | −0.0106 | **−0.0180** |
| per-case oracle | **+0.0288** | +0.0144 |

Trimming the *more faithful* alignment is worse and **halves the headroom** →
the trimmers are the problem, not Agent A's alignment.

### B10. The full pipeline on 100 real Pfam families

100 random Pfam families (≥40 sequences), deduplicated with `seqkit rmdup`,
sampled to ≤50, then run end-to-end: **llama3 decides** (`--policy bali`) →
align → ESM-2 analysis → Agent B → IQ-TREE tree.

| | |
|---|---|
| completed | **100 / 100** — alignment, tree and `decision.json` for every family |
| trees | 100 × IQ-TREE 2, 50 taxa each, SH-aLRT support on 47 internal nodes |
| median wall time | 656 s per family (the LLM's prefill dominates) |
| final alignments | gap **0.3679**, identity **0.3518**, 268 columns, SP 0.3488 |
| Agent B | **0 trimmed / 100 kept** — no tree, no evidence, so it abstains |
| the LLM's final word | 7 families (the fallback closed the loop in 93) |

**The policy does not transfer from BAliBASE to Pfam:**

| | pipeline (LLM + policy) | `mafft --auto` |
|---|---|---|
| gap fraction | 0.3679 | **0.3209** |
| identity | 0.3518 | **0.3554** |

Worse on **74/100** families (mean Δ gap **+0.047**): the LLM echoes *"gap >
0.15 → switch tools"* and asks for MUSCLE in 84/100 families, and on these
short-peptide families MUSCLE's alignment has a *higher* gap fraction.

**After the evidence-driven prompt** (the LLM reasons from what BAliBASE
measured instead of that script) and the churn fix, on the same 30 families:

| | before | after |
|---|---|---|
| iterations per family | 4 – 10 | **2 – 3** |
| wall time per family | 662 s | **389 s** |
| LLM timeouts | 170 / 100 families | **0 / 30** |
| gap vs the `mafft --auto` probe | +0.0470 (worse) | **−0.0015 (never worse)** |
| the LLM's tool = the learned policy's | 99 % (it followed the script) | 86 % (it reasons from the evidence) |

---

## Glossary — every statistics column

| column | meaning |
|---|---|
| **SP** | Sum-of-Pairs: fraction of reference residue pairs aligned correctly (0–1). |
| **TC** | Total Column: fraction of reference columns reproduced exactly (0–1, stricter than SP). |
| **Δ split recovery** | change in the *tree* metric when trimming vs not trimming (family-level mean). |
| **Δ SP / Δ TC** | policy minus baseline on the same cases. |
| **95 % CI** | cluster bootstrap over **families** (replicates are clustered → family is the unit). |
| **Wilcoxon p** | paired non-parametric test (candidate vs `none` or policy vs baseline). |
| **p (Holm)** | Wilcoxon p corrected for testing 13 candidates at once. |
| **rank-biserial** | effect size next to the p-value: −1 = always worse, 0 = no effect, +1 = always better. |
| **sign dominance** | fraction of families where the candidate wins minus the fraction it loses. |
| **MDD** | minimum detectable difference at 95 % power — the smallest effect this test could have seen. |
| **oracle** | per-case best candidate: the ceiling if the right choice were always made. |
| **regret** | oracle − policy: what the policy leaves on the table. |
| **W / T / L** | cases won / tied / lost vs the baseline. |
| **steps** | aligner decisions per case (probe → select → accept). |
| **AUC** | area under the ROC curve: how well an observable predicts the tree outcome. |
| **TRAIN / DEV / TEST** | fit the models / choose the signal / score once after freezing. |

---

## Benchmark leaderboard (same cases for every method)

| dataset | n | method | SP | TC | sec/case |
|---|---|---|---|---|---|
| bali3 | 10 | mafft | 0.670 | 0.443 | 1.7 |
| bali3 | 10 | muscle | 0.728 | 0.529 | 1.5 |
| bali3 | 8 | pipeline (previous LLM loop) | 0.145 | 0.034 | 133.1 |
| bali3 | 8 | pipeline (LLM + policy) | 0.515 | 0.290 | 172.0 |
| bali3 | 10 | **pipeline (learned policy)** | **0.728** | **0.529** | **9.9** |
| sabre | 40 | mafft | 0.736 | 0.539 | 1.3 |
| sabre | 40 | muscle | 0.740 | 0.552 | 1.3 |
| sabre | 40 | **pipeline (learned policy)** | **0.740** | **0.552** | **7.7** |
| sabre | 28 | pipeline (previous LLM loop) | 0.651 | 0.443 | 204.0 |

---

## Two verdicts

- **Agent A** — the learned chooser beats the fixed default by **+0.0084 SP**
  on 76 unseen cases with a **+0.0001** selection-overfitting gap, runs in
  1.9 steps/case, and matches the best fixed aligner exactly on the external
  SABRE set. Remaining regret: 0.0102.
- **Agent B** — trimming is **not worth it** on this data: it helps the tree
  in 123/360 cases but deletes the best-fitting columns, the harm is stable
  across train/dev/test (−0.0711 Holm p 3.8e-07), and the helpful subset is
  unpredictable (AUC 0.53) → the learned policy answers **none**.
- **Agent B, second look (2026-12-08)** — three new experiments make that
  verdict stronger, not weaker: **(a)** no tree-free proxy predicts the
  tree-based outcome (every rule ≤ 0 on dev, the oracle is +0.0354) → a new
  MSA *cannot* be trimmed without tree supervision; **(b)** trimming the
  *more faithful* alignment (the true simulated MSA) is **worse**
  (bmge −0.1245 vs −0.0662) and halves the oracle headroom → the trimmers are
  the problem, not Agent A's alignment; **(c)** a recalibrated threshold that
  *can* fire (out-of-fold calibrated, tree-gain objective) trims 14 % of the
  rows and still loses (−0.0073 on the held-out test) → the conservative
  policy stays shipped.
