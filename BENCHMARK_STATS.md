# BENCHMARK_STATS — every statistic, one document

**Generated:** 2026-12-03 · **Branch:** `main` @ `b6344cd` · **§10 updated:** 2026-12-07

Single aggregation of all benchmark statistics in this repository. Every section
names its source artifact and date. Planned-but-unrun statistics are tracked under
[§10 Planned statistics](#10-planned-statistics) rather than omitted silently —
four of the five were produced on 2026-12-07, one remains open.

Narrative and methods live in [PIPELINE_REPORT.md](PIPELINE_REPORT.md).
This file is the numbers.

## Source artifacts

| artifact | date | feeds |
|---|---|---|
| `benchmark/results/evaluate.json` | 2026-12-01 09:24 | §1 held-out test |
| `benchmark/results/evaluate.jsonl` | 2026-12-01 09:24 | §1 per-case (76 rows, not reproduced here) |
| `benchmark/results/cv_policy.json` | 2026-12-01 09:06 | §2 5-fold CV |
| `benchmark/results/split.json` | 2026-11-28 10:31 | §2 split counts |
| `benchmark/results/sweep.jsonl` | 2026-12-01 09:02 | §3 action vocabulary |
| `report.txt` (from `results.jsonl`) | 2026-12-01 13:10 | §4–§5 leaderboard |
| `benchmark/results/results.jsonl` | 2026-12-01 09:44 | §4 raw leaderboard rows (194 ok / 16 failed) |
| `benchmark/data/bench1.0/{bali3,sabre}/qscore/` | (bundled) | §5.1–§5.3 published oracle (13 methods) |
| `agent_b/reports/phase1_trees.md` | 2026-12-01 20:05 | §9.1 tree validation |
| `agent_b/reports/build_training_trees.md` / `.json` | 2026-12-01 20:05 | §9.2 assembly + exclusions |
| `agent_b/results/tool_versions.txt` | 2026-12-01 10:36 | §9.3 tool versions |
| `agent_b/reports/phase3_metrics.md` | 2026-12-01 | §6.9 synthetic dry-run |
| `agent_b/reports/phase5_esm_trimmer.md` | 2026-12-01 | §6.8 ESM trimmer validation |
| `agent_b/reports/phase6_report.md` | 2026-12-02 11:45 | §6–§8 Agent B train + composite |
| `agent_b/reports/phase6_test_evaluation.md` | 2026-12-02 11:45 | §7 Agent B test |
| `agent_b/reports/composite_tuning.md` | 2026-12-02 | §8 weight sweep |
| `knowledge/sim_trim_policy.json` | 2026-12-02 11:44 | §6.6a τ / sizes / `cross_validation` |
| `agent_b/rag_store/trim_observations.jsonl` | 2026-12-02 | §6 raw (360 records × 13 candidates), §6.6b–d |
| `REVIEW_BRIEF.md` §6 | 2026-12-02 | §5.4 published-qscore cross-check |

**Superseded / stale (do not use):** `benchmark/results/leaderboard.csv`
(2026-11-28, 3 rows, conflicts with `report.txt`).

---

## 1. Agent A — held-out test (BAliBASE, 76 cases)

Source: `benchmark/results/evaluate.json` · 2026-12-01 · split `test`, never
swept, no SP/TC seen during learning. Oracle on.

| metric | learned policy | `mafft --auto` | Δ |
|---|---|---|---|
| SP (mean) | **0.9040** | 0.8956 | **+0.0084** |
| TC (mean) | **0.6452** | 0.618 | +0.027 |
| W / T / L | 40 / 8 / 28 | | |
| steps per case | 1.92 | 1.00 | |
| runtime per case | 19.4 s | 1.7 s | |
| oracle SP | 0.9141 | | |
| regret | **0.0102** | | |
| final tool mix | `muscle:align` 70, `mafft:--auto` 6 | | |

### Per BAliBASE class

| class | n | policy SP | baseline SP | Δ |
|---|---|---|---|---|
| ref11 | 14 | 0.8041 | 0.7606 | **+0.0435** |
| ref12 | 18 | 0.9391 | 0.9390 | +0.0001 |
| ref20 | 16 | 0.9624 | 0.9551 | +0.0073 |
| ref30 | 12 | 0.8695 | 0.8799 | -0.0104 |
| ref40 | 10 | 0.9271 | 0.9308 | -0.0037 |
| ref50 | 6 | 0.9061 | 0.8951 | +0.0110 |

---

## 2. Agent A — overfitting audit

### 2.1 Supervision leakage

- test cases inside the sweep / supervision data: **0 / 76**
- oracle fields present on test rows: **0**

### 2.2 Group split (`split.json`, seed 42, 60/20/20 by BB group)

| split | groups | cases |
|---|---|---|
| train | 131 | 233 |
| dev | 44 | 77 |
| test | 43 | 76 |
| **total** | 218 | **386** |

### 2.3 5-fold CV of the threshold selection (`cv_policy.json`, pool = 310)

| fold | n_fit | n_held | in-sample SP | held-out SP | held-out SP (start params) | id_cut | gap_cut |
|---|---|---|---|---|---|---|---|
| 0 | 248 | 62 | 0.8793 | 0.9059 | 0.9052 | 0.45 | 0.20 |
| 1 | 248 | 62 | 0.8797 | 0.9045 | 0.9030 | 0.40 | 0.20 |
| 2 | 248 | 62 | 0.8914 | 0.8578 | 0.8570 | 0.40 | 0.20 |
| 3 | 248 | 62 | 0.8888 | 0.8681 | 0.8677 | 0.40 | 0.20 |
| 4 | 248 | 62 | 0.8841 | 0.8864 | 0.8861 | 0.45 | 0.25 |
| **mean** | | | **0.8847** | **0.8845** | 0.8838 | | |

- selection overfit gap (held-out - in-sample): **+0.0001**
- Hill / ESM / trim cutoffs: `None` in every fold (learned inactive)

### 2.4 Out-of-sample mode comparison (same 5-fold protocol)

| mode | held-out SP |
|---|---|
| thresholds (shipped) | 0.8845 |
| class table | 0.8840 |
| decision tree | 0.8802 |
| always-muscle | **0.8846** |

No observable-based selector beats always-MUSCLE.

### 2.5 External dataset (SABRE, test-only)

Learned policy = MUSCLE exactly: SP **0.740** / TC **0.552** at **7.7 s/case**
(previous LLM loop: 204 s/case). See §5.

---

## 3. Agent A — measured action vocabulary

Source: `sweep.jsonl` / PIPELINE_REPORT §2.4 · train+dev (310 cases) mean SP:

| action | SP |
|---|---|
| `muscle:align` | **0.8846** |
| `muscle:super5` | 0.8681 |
| `mafft:--auto` + `--op 2 --ep 0.123` | 0.8672 |
| `mafft:--auto` | 0.8643 |
| `mafft:--globalpair` + `--op 2 --ep 0.123` | 0.8563 |
| `mafft:--globalpair` | 0.8547 |
| `mafft:--localpair` + `--op 2 --ep 0.123` | 0.8434 |
| `mafft:--localpair` | 0.8431 |
| `mafft:--genafpair` + `--op 2 --ep 0.123` | 0.8288 |
| `mafft:--genafpair` | 0.8287 |
| `mafft:--retree 1` | 0.8070 |

Parameter variants win ~30 % of cases as per-case best and raise the oracle by
+0.0030.

---

## 4. Benchmark leaderboard — full columns

Source: `report.txt` (generated 2026-12-01 13:10 from `results.jsonl`;
**194 rows ok / 16 failed**; files `bali3`, `sabre`).
`sec_μ` = mean runtime, `sec_med` = median. `gap%`/`hill_q1`/`cons`/`ident`/
`aln_len`/`in_len` are our internal metrics, **not** ground truth (see glossary §4.3).

#### 4.1 Leaderboard

| dataset | method | n | SP | SP_med | TC | gap% | hill_q1 | cons | ident | aln_len | in_len | sec_μ | sec_med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bali3 | mafft | 10 | 0.670 | 0.670 | 0.443 | 34.0 | 2.48 | 0.038 | 0.212 | 473.4 | 315.0 | 1.7 | 1.6 |
| bali3 | muscle | 10 | 0.728 | 0.736 | 0.529 | 38.4 | 2.17 | 0.035 | 0.203 | 519.2 | 315.0 | 1.5 | 1.5 |
| bali3 | pipeline (prev. LLM loop) | 8 | 0.145 | 0.077 | 0.034 | 6.5 | 3.70 | 0.049 | 0.153 | 310.0 | 333.1 | 133.1 | 133.6 |
| bali3 | **pipeline_learned** | 10 | **0.728** | 0.736 | **0.529** | 38.4 | 2.17 | 0.035 | 0.203 | 519.2 | 315.0 | **9.9** | 9.3 |
| bali3 | pipeline_llm | 8 | 0.515 | 0.606 | 0.290 | 10.7 | 3.45 | 0.051 | 0.180 | 337.8 | 333.1 | 172.0 | 185.4 |
| sabre | mafft | 40 | 0.736 | 0.845 | 0.539 | 23.5 | 2.21 | 0.044 | 0.274 | 209.2 | 153.5 | 1.3 | 1.3 |
| sabre | muscle | 40 | 0.740 | 0.848 | 0.552 | 24.2 | 2.16 | 0.042 | 0.267 | 214.4 | 153.5 | 1.3 | 1.2 |
| sabre | pipeline (prev. LLM loop) | 28 | 0.651 | 0.705 | 0.443 | 10.4 | 2.73 | 0.044 | 0.240 | 160.9 | 146.0 | 204.0 | 215.9 |
| sabre | **pipeline_learned** | 40 | **0.740** | 0.848 | **0.552** | 24.2 | 2.16 | 0.042 | 0.267 | 214.4 | 153.5 | **7.7** | 6.7 |

#### 4.2 Best result, conserved / diverse, by-class

**Best:** mean SP & TC — muscle on sabre (0.740 / 0.552, n=40).
Best single case — muscle `bali3/BB11001` SP=1.000 TC=1.000 (4 seqs, 57 ref cols).

**Conserved sets** (pctid ≥ 30 %):

| dataset | method | n | SP | TC | gap% | aln_len | sec_μ |
|---|---|---|---|---|---|---|---|
| bali3 | mafft | 1 | 0.611 | 0.000 | 66.1 | 289.0 | 1.4 |
| bali3 | muscle | 1 | 0.611 | 0.000 | 66.8 | 295.0 | 1.3 |
| bali3 | pipeline | 1 | 0.000 | 0.000 | 2.5 | 56.0 | 127.2 |
| bali3 | pipeline_learned | 1 | 0.611 | 0.000 | 66.8 | 295.0 | 6.0 |
| bali3 | pipeline_llm | 1 | 0.611 | 0.000 | 2.5 | 56.0 | 272.0 |
| sabre | mafft | 10 | 0.901 | 0.814 | 16.0 | 192.9 | 1.3 |
| sabre | muscle | 10 | 0.898 | 0.801 | 15.4 | 192.2 | 1.3 |
| sabre | pipeline | 8 | 0.850 | 0.702 | 8.6 | 168.4 | 197.1 |
| sabre | pipeline_learned | 10 | 0.898 | 0.801 | 15.4 | 192.2 | 7.2 |

**Diverse sets** (pctid < 30 %):

| dataset | method | n | SP | TC | gap% | aln_len | sec_μ |
|---|---|---|---|---|---|---|---|
| bali3 | mafft | 9 | 0.677 | 0.493 | 30.4 | 493.9 | 1.7 |
| bali3 | muscle | 9 | 0.740 | 0.588 | 35.2 | 544.1 | 1.5 |
| bali3 | pipeline | 7 | 0.166 | 0.039 | 7.1 | 346.3 | 134.0 |
| bali3 | pipeline_learned | 9 | 0.740 | 0.588 | 35.2 | 544.1 | 10.3 |
| bali3 | pipeline_llm | 7 | 0.502 | 0.331 | 11.9 | 378.0 | 157.7 |
| sabre | mafft | 30 | 0.680 | 0.448 | 25.9 | 214.6 | 1.3 |
| sabre | muscle | 30 | 0.688 | 0.469 | 27.1 | 221.8 | 1.3 |
| sabre | pipeline | 20 | 0.572 | 0.339 | 11.1 | 157.8 | 206.7 |
| sabre | pipeline_learned | 30 | 0.688 | 0.469 | 27.1 | 221.8 | 7.9 |

**By BAliBASE class** — the harness scored bali3 limited to 10 cases, all
`ref11` (BBS* merged into base class); no ref12–ref50 rows exist in `report.txt`:

| class | method | n | SP | TC | gap% | sec_μ |
|---|---|---|---|---|---|---|
| ref11 | mafft | 10 | 0.670 | 0.443 | 34.0 | 1.7 |
| ref11 | muscle | 10 | 0.728 | 0.529 | 38.4 | 1.5 |
| ref11 | pipeline | 8 | 0.145 | 0.034 | 6.5 | 133.1 |
| ref11 | pipeline_learned | 10 | 0.728 | 0.529 | 38.4 | 9.9 |
| ref11 | pipeline_llm | 8 | 0.515 | 0.290 | 10.7 | 172.0 |

(Full per-class test deltas for the **held-out evaluation** are in §1 — that is
a different, larger bali3 run: 76 cases across ref11..ref50.)

#### 4.3 Column glossary (from `report.txt`)

| column | meaning |
|---|---|
| SP | Sum-of-Pairs / Q-score vs reference over assessment (uppercase) columns. Higher better, 0..1 |
| SP_med | median SP across cases (SP is the mean) |
| TC | fraction of reference columns reproduced exactly; stricter than SP |
| gap% | 100 × gap_fraction — internal quality gate, **not** ground truth |
| hill_q1 | mean per-column exp(Shannon entropy, nats), gaps excluded; 1 = conserved |
| cons | mean 1 - H/Hmax (Shannon base 2); higher = more conserved |
| ident | mean pairwise identity over non-gap positions |
| aln_len / in_len | produced MSA columns / mean ungapped input length |
| sec_μ / sec_med | mean / median wall-clock seconds per case |
| cons/div | pctid ≥ 30 % = conserved, < 30 % = diverse (`info/pctids.txt`) |
| class | BAliBASE ref set from case id (ref11 equidistant … ref50 repeats) |
| sp_score | **internal** SP approximation without a reference — do not confuse with SP |
| pearson_r | correlation of our metric vs reference SP (`report.py --corr`, run 2026-12-07 → `report.txt` §CORRELATION) |

---

## 5. SABRE cross-check (test-only, never learned on)

`dataset_roles.py`: `TEST_ONLY_DATASETS = {"sabre"}` — split/sweep/learner refuse it.

**Scorer vs published qscore** (same 40 cases; REVIEW_BRIEF §6):

| tool | published SP / TC | ours |
|---|---|---|
| mafft6.603linsi | 0.734 / 0.542 | — |
| mafft6.603ginsi | 0.712 / 0.498 | — |
| kalign2 | 0.740 / 0.565 | — |
| clw (T-Coffee) | 0.696 / 0.463 | — |
| fsa | 0.662 / 0.442 | — |
| our `mafft --auto` | — | 0.736 / 0.539 |
| our `muscle:align` | — | **0.740 / 0.552** |
| our learned policy | — | **0.740 / 0.552** (= muscle exactly) |

### 5.0 The pipeline re-measured on SABRE (2026-12-16, test-only)

The same 40 cases, the same scorer, the **decision engine** (llama3 + the
learned evidence) against the aligners and the learned policy
(`src/benchmark/eval_sabre.py` → `benchmark/results/sabre_run/`):

| method | n | SP | TC | s/case |
|---|---|---|---|---|
| `mafft --auto` | 40 | 0.7356 | 0.5392 | 1.3 |
| `muscle:align` | 40 | 0.7401 | 0.5521 | 1.3 |
| the learned policy (no LLM) | 40 | 0.7465 | 0.5590 | 7.9 |
| **the decision engine (LLM)** | 40 | **0.7472** | **0.5605** | 190.4 |
| *the previous LLM loop (2026-08)* | 28 | *0.6513* | *0.4429* | *204.0* |
| *published `kalign2` (qscore oracle)* | 423 | *0.740* | *0.565* | – |
| *published `mafft6.603linsi` (qscore oracle)* | 423 | *0.734* | *0.542* | – |

- **The decision engine is the best of the four arms** (SP 0.7472 / TC 0.5605),
  and it is **+0.096 SP above the previous LLM loop** — that loop used to
  collapse on this data because its fallback *trimmed* the alignment (SP 0.651,
  TC 0.443).
- It agreed with the learned policy on **39 / 40** cases and **improved 1**
  (better on 1, worse on 0).
- 40 / 40 trees, 0 errors, **0 LLM fallbacks** (every case was decided by the
  LLM, none by the fallback).
- The cost is the LLM: 190 s/case (median 213 s) against 7.9 s for the policy
  alone — the same trade as on BAliBASE.

**The test-only guarantee held.** The harness ran with an **isolated** knowledge
base (`MSA_KNOWLEDGE_DIR`) while the two policy files were pinned to the
shipped ones (`MSA_BALI_POLICY`, `AGENTB_POLICY`, read-only), and it asserts
that the shipped knowledge base is unchanged: **2 780 experiments before, 2 780
after** ✓. No SABRE case can reach the learning path (`dataset_roles.TEST_ONLY`)
nor the shipped KB.

### 5.1 Published qscore oracle — bali3 (13 methods)

Source: `benchmark/data/bench1.0/bali3/qscore/*` (bundled BAliBASE qscore
outputs). Mean SP / TC per method over **386 cases** (prankfclwtree n=373).
These are the published aligners the harness's SP/TC is checked against; they are
**not** run through our pipeline.

| method | n | SP | TC |
|---|---|---|---|
| mus4 | 386 | **0.889** | **0.642** |
| pc1.12 | 386 | 0.883 | 0.619 |
| probalign | 386 | 0.878 | 0.607 |
| mafft6.603linsi | 386 | 0.878 | 0.616 |
| mafft6.603einsi | 386 | 0.873 | 0.607 |
| mummals | 386 | 0.870 | 0.586 |
| mafft6.603ginsi | 386 | 0.866 | 0.587 |
| fsamaxsn | 386 | 0.863 | 0.579 |
| kalign2 | 386 | 0.836 | 0.526 |
| fsa | 386 | 0.803 | 0.469 |
| dialignt | 386 | 0.788 | 0.465 |
| clw | 386 | 0.787 | 0.447 |
| prankfclwtree | 373 | 0.734 | 0.352 |

### 5.2 Published qscore oracle — sabre (13 methods)

Source: `benchmark/data/bench1.0/sabre/qscore/*`. Mean SP / TC over **423 cases**
(prankfclwtree n=422). Full table (the 40-case subset in §5 is the one our
scorer was cross-checked against).

| method | n | SP | TC |
|---|---|---|---|
| mummals | 423 | **0.621** | **0.424** |
| pc1.12 | 423 | 0.597 | 0.392 |
| probalign | 423 | 0.595 | 0.386 |
| mus4 | 423 | 0.593 | 0.389 |
| mafft6.603linsi | 423 | 0.579 | 0.368 |
| mafft6.603ginsi | 423 | 0.566 | 0.354 |
| mafft6.603einsi | 423 | 0.566 | 0.361 |
| fsamaxsn | 423 | 0.539 | 0.332 |
| kalign2 | 423 | 0.521 | 0.332 |
| clw | 423 | 0.519 | 0.316 |
| dialignt | 423 | 0.502 | 0.292 |
| prankfclwtree | 422 | 0.490 | 0.280 |
| fsa | 423 | 0.459 | 0.259 |

### 5.3 Per-case oracle winner counts (sabre, all 423 cases)

Source: `src/benchmark/labels.py --dataset sabre` output (per-case argmax over the
13 published methods):

| method | cases won |
|---|---|
| mummals | 131 |
| clw | 69 |
| probalign | 49 |
| pc1.12 | 39 |
| mafft6.603einsi | 27 |
| kalign2 | 26 |
| mafft6.603linsi | 26 |
| mafft6.603ginsi | 20 |
| fsamaxsn | 16 |
| dialignt | 10 |
| prankfclwtree | 7 |
| fsa | 3 |
| mus4 | 0 |

---

## 6. Agent B — train-set tree statistics

Source: `phase6_report.md` (2026-12-02 11:45) from `trim_observations.jsonl`
(**60 families**, 6 replicates = **360 records**, 13 candidates).
Unit of analysis = **family** (replicates clustered).

### 6.1 Per-strategy means

| action | n | recovery | nRF | d_mantel | composite | ARI | dlnl/site | % cols removed | sec | failures | better/similar/worse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `none` | 360 | 0.7280 | 0.5093 | 0.0732 | 0.4220 | -0.0833 | 0.0 | 0.0 | 7.71 | 0 | — (baseline) |
| `bmge_default` | 360 | 0.6569 | 0.6289 | 0.0984 | 0.5228 | -0.1182 | -14.30 | 74.20 | 7.55 | 0 | 71 / 56 / 233 |
| `trimal_automated1` | 360 | 0.6826 | 0.5893 | 0.0914 | 0.4898 | -0.1062 | -13.28 | 71.55 | 5.31 | 0 | 96 / 37 / 227 |
| `trimal_gappyout` | 360 | 0.7157 | 0.5291 | 0.0786 | 0.4390 | -0.0850 | -17.74 | 66.03 | 5.60 | 0 | 123 / 57 / 180 |
| `esm_trim_g{30,50,70}_q{10,25,40}` (9) | 360 ea | ≈0.728 | ≈0.509 | 0.0732 | ≈0.422 | ≈-0.083 | 0.0 | 0.0 | ≈7.7 | 0 | ≈0 / 360 / ≈0 |
| oracle (composite) | 360 | 0.7578 | 0.4560 | 0.0725 | 0.3793 | -0.0524 | -7.32 | 37.04 | 7.21 | 0 | — |
| oracle (split recovery) | 360 | 0.7619 | 0.4560 | 0.0752 | 0.3799 | -0.0512 | -4.96 | 23.89 | 7.20 | 0 | — |

ESM variants (individual label rows, phase6): g30_q10 0/360/0 · g30_q25 0/360/0 ·
g30_q40 0/359/1 · g50_q10 1/359/0 · g50_q25 0/360/0 · g50_q40 1/359/0 ·
g70_q10 1/359/0 · g70_q25 0/360/0 · g70_q40 0/360/0.

### 6.2 Inferential statistics (Δ split recovery vs `none`)

| action | Δ recovery | 95 % CI (cluster bootstrap) | median Δ | Wilcoxon p | p (Holm) | rank-biserial | sign dominance |
|---|---|---|---|---|---|---|---|
| `bmge_default` | -0.0711 | [-0.0944, -0.0491] | -0.0575 | 1.252e-07 | 3.755e-07 | -0.812 | -0.667 |
| `trimal_automated1` | -0.0454 | [-0.0602, -0.0305] | -0.0439 | 5.244e-07 | 1.049e-06 | -0.757 | -0.567 |
| `trimal_gappyout` | -0.0123 | [-0.0190, -0.0058] | -0.0106 | 9.544e-04 | 9.544e-04 | -0.507 | -0.467 |
| `esm_trim_g50_q40` | -0.0002 | [-0.0005, +0.0000] | +0.0000 | — | — | -1.000 | -0.017 |
| `esm_trim_g50_q10`, `g70_q10` | -0.0001 | [-0.0003, +0.0000] | +0.0000 | — | — | -1.000 | -0.017 |
| other 6 ESM variants | +0.0000 | [+0.0000, +0.0000] | +0.0000 | — | — | +0.000 | +0.000 |

**MDD at 95 % power (60 families):** trimal_gappyout 0.0096 · trimal_automated1 0.0212 ·
bmge_default 0.0328 · esm_trim_g50_q10 0.0002 · esm_trim_g50_q40 0.0005 ·
esm_trim_g70_q10 0.0002. Harmful effects are 1.3–7× the detectable size.

### 6.3 Label distribution (Wilson 95 % CIs)

| action | better | similar | worse |
|---|---|---|---|
| `bmge_default` | 71 (20 %) [0.16, 0.24] | 56 (16 %) [0.12, 0.20] | 233 (65 %) [0.60, 0.69] |
| `trimal_automated1` | 96 (27 %) [0.22, 0.31] | 37 (10 %) [0.08, 0.14] | 227 (63 %) [0.58, 0.68] |
| `trimal_gappyout` | 123 (34 %) [0.29, 0.39] | 57 (16 %) [0.12, 0.20] | 180 (50 %) [0.45, 0.55] |
| ESM variants (each) | 0–1 (0 %) [0.00, 0.02] | 359–360 (≈100 %) [0.98, 1.00] | 0–1 (0 %) [0.00, 0.02] |

### 6.4 Paired differences vs `none` (bootstrap 95 % CI)

| action | Δ recovery | Δ dlnl/site | Δ composite |
|---|---|---|---|
| `bmge_default` | -0.0711 [-0.0860, -0.0550] | -14.30 [-15.30, -13.31] | +0.1008 [+0.0794, +0.1204] |
| `trimal_automated1` | -0.0454 [-0.0579, -0.0331] | -13.28 [-14.38, -12.12] | +0.0677 [+0.0506, +0.0851] |
| `trimal_gappyout` | -0.0123 [-0.0194, -0.0052] | -17.74 [-19.51, -16.06] | +0.0170 [+0.0072, +0.0270] |
| ESM variants | ≈0 | 0 | ≈0 |

### 6.5 Deleted-column lnL (tree vs lnL disagreement)

| action | max composite | mean deleted-column lnL | tree says better, lnL says destroyed |
|---|---|---|---|
| `bmge_default` | 0.948 | -7054.6 | 71 |
| `trimal_automated1` | 0.963 | -7057.7 | 96 |
| `trimal_gappyout` | 0.943 | -4170.3 | 123 |
| ESM variants | 0.934 | 0.0 | 0 |

The tree-level composite is the verdict; lnL is the explanation.

### 6.6 Nested CV + learned selection (train)

- nested CV (models **and** thresholds re-fitted per fold): trim rate **2.1 %**,
  Δ recovery **-0.0153 [-0.0228, -0.0057]** (prose in PIPELINE_REPORT §3.4 /
  agent_b README; no separate fold-level log artifact)
- exact artifact numbers (`sim_trim_policy.json` → `cross_validation`):
  `n_folds` 5 · `families` 5 · `n_rows` 2808 · `trim_rate` **0.0214** ·
  `d_recovery` **-0.015286** · `ci_lo` **-0.022778** · `ci_hi` **-0.005731**
- learned selection calls on the 355 scored train rows:
  **none 346**, esm_trim_g50_q40 4, trimal_automated1 2, bmge_default 2,
  trimal_gappyout 1 → **none 346/355**
- per-case oracle headroom (Δ split recovery): **+0.0299**
  (`phase6_report.md` headline — supersedes the older +0.0310 still quoted in
  some summary docs; see §11)

#### 6.6a Learned policy artifact (`knowledge/sim_trim_policy.json`)

Fitted thresholds τ (signal `d_recovery`; rule: trim candidate *c* only when its
predicted tree delta clears τ_c). Created **2026-12-02 11:44:18**, owner `agent_b`.
Trained on `trim_observations.jsonl` (`trained` block): **360 records / 4680 rows**,
**3042 train / 1092 dev** rows, **39 + 14 families**, family-level deterministic
split (`src/agent_b/core/splits.py`). Model: GBR ensemble,
`threshold` 0.5, `use_rag` false, 13 feature names.

Only **6 of 13** candidates have fitted outcome models
(`model.candidates_with_models`); the other 7 are `None` in
`outcome_models.joblib`.

| candidate | τ (`threshold_rule.taus`) | model fitted |
|---|---|---|
| `bmge_default` | 0.129471 | yes (GBR) |
| `trimal_automated1` | 0.118691 | yes |
| `trimal_gappyout` | 0.149666 | yes |
| `esm_trim_g50_q10` | -0.0 | yes |
| `esm_trim_g50_q40` | 0.000111 | yes |
| `esm_trim_g70_q10` | -0.0 | yes |
| `esm_trim_g30_q{10,25,40}` | 0.0 | no |
| `esm_trim_g50_q25` | 0.0 | no |
| `esm_trim_g70_q{25,40}` | 0.0 | no |
| `none` | — (baseline / default) | no |

Adopted composite (`composite` block): weight **0.80** on nRF, form `sum` →
AUC **0.9316**, lnL-verdict agreement **0.9218** (matches §8).
Default action: `none`; default trim action: `none`; margin 0.0.

#### 6.6b Family split membership

Source: `trim_observations.jsonl` (`split` + `family` fields). 234 train / 84 dev /
42 test records → **39 / 14 / 7 families** × 6 replicates.

| split | n | family IDs |
|---|---|---|
| train | 39 | RefOG001, 005, 006, 007, 009, 012, 015, 016, 018, 019, 021, 022, 024, 025, 026, 027, 028, 030, 031, 032, 033, 034, 035, 037, 038, 040, 042, 043, 044, 045, 046, 052, 056, 058, 059, 062, 063, 067, 069 |
| dev | 14 | RefOG004, 017, 020, 023, 029, 047, 048, 049, 050, 051, 060, 066, 068, 070 |
| test | 7 | RefOG003, 008, 014, 036, 039, 041, 055 |

#### 6.6c Dataset difficulty (expected identity)

Per-family `difficulty.expected_identity` from `trim_observations.jsonl` (60 families):

| stat | value |
|---|---|
| min / median / max | **0.0156 / 0.3387 / 0.9539** |
| mean | 0.3409 |
| identity < 0.1 | 3 families |
| identity < 0.3 | 23 families |
| identity ≥ 0.3 | 37 families |

#### 6.6d Noise floor

`noise_floor.composite_spread` present on **355 / 360** records (same alignment,
≥3 seeds):

| stat | value |
|---|---|
| median spread | **2e-06** |
| max spread | 0.373455 |
| spread < 1e-4 | 265 |
| spread ≥ 1e-3 | 77 |

Differences below the observed spread count as ties (phase0 §5 design rule).

### 6.7 Verdict

**Do not trim.** All three real trimmers are significantly worse on split
recovery; ESM variants are neutral. Oracle headroom exists (+0.0299) but is not
predictable from observables.

### 6.8 ESM trimmer validation (BAliBASE core deletion)

Source: `phase5_esm_trimmer.md`. Question: does column deletion hit
**core columns** (conserved blocks) or **gap-rich junk**?

| case | removed | core deleted | non-core deleted |
|---|---|---|---|
| BB11002 | 4 / 288 (1.4 %) | 4 | 0 |
| BB11003 | 1 / 613 (0.2 %) | 1 | 0 |
| BB11004 | 0 / 590 (0 %) | 0 | 0 |
| BB11005 | 8 / 740 (1.1 %) | 7 | 1 |
| BB11006 | 6 / 471 (1.3 %) | 6 | 0 |
| **total** | **0.8 % of columns** | **19** | **1** |

Comparison of total fraction of columns removed (same BAliBASE-like input):

| method | % columns removed |
|---|---|
| ESM trimmer (this work) | **0.8 %** (median case 1.3 %) |
| BMGE `-i/-t AA` | ~53 % |
| trimAl `-gappyout` | 88 % |

Version note: ESM importance alone (without the alignment conservation term)
deleted **54 core vs 13 non-core**; adding the alignment's own column agreement
(W_ALIGN = 0.5) reduced that to **19 vs 1**.

Gap-rich vs core — fraction of gap-rich columns that are also core (high means
gap-rich and core coincide, so a gap-based trimmer cannot separate them):

| case | gap-rich (gap ≥ 0.5) | of which core | mean gap | mean conservation |
|---|---|---|---|---|
| BB11005 | 378 / 740 | **303 (80 %)** | 0.76 | 0.62 |
| BB11006 | 261 / 471 | **219 (84 %)** | 0.71 | 0.69 |
| BB11002 | 225 / 288 | **221 (98 %)** | 0.82 | 0.88 |

**Finding:** on these BAliBASE sets gap-rich columns *are* core columns, so an
aggressive gap-based trimmer (gappyout, 88 %) destroys signal; ESM's 0.8 % is
conservative by construction. Mechanism matches Agent A's measured trim deltas
(SP −0.008…−0.036 per band).

### 6.9 Synthetic dry-run (10-taxon AliSim)

Source: `phase3_metrics.md` §6. AliSim (LG, seed 42) on a 10-taxon tree →
**483 columns**; metric definitions validated end-to-end before real trees existed.

| action | composite_strict | nRF | d_mantel | recovery | ΔlnL/site | columns | label |
|---|---|---|---|---|---|---|---|
| `none` | 0.286 | 0.286 | 0.128 | 1.000 | baseline | 483 → 483 | similar |
| `trimal_gappyout` | 0.286 | 0.286 | 0.133 | 1.000 | **−34.94** | 483 → 60 | worse |
| `bmge_default` | 0.286 | 0.286 | 0.180 | 1.000 | **−2.65** | 483 → 229 | worse |

Both trimmers keep topology (recovery 1.0) but the **likelihood of the generating
topology drops** — trimAl's column cut costs ~35 lnL per site, pointing the same
way as the BAliBASE finding (§6.8).

---

## 7. Agent B — held-out test (7 families, scored once)

Source: `phase6_test_evaluation.md` (2026-12-02 11:45).
Families: RefOG003, 008, 014, 036, 039, 041, 055. Signal `d_recovery`,
thresholds from train, signal chosen on dev, labels after freeze.

### 7.1 Learned selection

- rows: **504** · trimmed **24 (5 %)** · families with a trim: **1/7**
- Δ split recovery: **-0.0087** (95 % CI [-0.0087, -0.0087], cluster bootstrap)
- Wilcoxon p = — · rank-biserial -0.400 · sign dominance -0.042
- MDD @ 95 % power (7 families): **0.053611**

| action | times chosen |
|---|---|
| `none` | 480 |
| `esm_trim_g50_q40` | 24 |

### 7.2 Every candidate vs `none` on the test families

| action | Δ recovery | 95 % CI | Wilcoxon p |
|---|---|---|---|
| `bmge_default` | -0.0957 | [-0.1622, -0.0436] | 0.01562 |
| `trimal_automated1` | -0.0479 | [-0.0673, -0.0283] | 0.01562 |
| `trimal_gappyout` | -0.0108 | [-0.0250, +0.0001] | 0.1562 |
| 9 × `esm_trim_*` | +0.0000 | [+0.0000, +0.0000] | — |

---

## 8. Composite weight sweep (full 22 rows)

Source: `composite_tuning.md`. `composite = w·nRF + (1-w)·(1-mantel)/2` (sum) or
weighted geometric (geo). Adopted: **w = 0.80, sum** (AUC 0.9316).

| form | w | AUC vs tree outcome | lnL-verdict agreement | max composite | bounded |
|---|---|---|---|---|---|
| sum | 0.50 | 0.9113 | 92.1 % | 0.907 | yes |
| sum | 0.55 | 0.9165 | 92.1 % | 0.916 | yes |
| sum | 0.60 | 0.9262 | 92.2 % | 0.926 | yes |
| sum | 0.65 | 0.9312 | 92.0 % | 0.935 | yes |
| sum | 0.70 | 0.9314 | 92.2 % | 0.944 | yes |
| sum | 0.75 | 0.9315 | 92.0 % | 0.954 | yes |
| **sum** | **0.80 ←** | **0.9316** | **92.2 %** | **0.963** | yes |
| sum | 0.85 | 0.9316 | 92.0 % | 0.972 | yes |
| sum | 0.90 | 0.9316 | 92.2 % | 0.981 | yes |
| sum | 0.95 | 0.9316 | 92.0 % | 0.991 | yes |
| sum | 1.00 | 0.9480 | 86.6 % | 1.000 | yes |
| geo | 0.50 | 0.7468 | 92.1 % | 0.902 | yes |
| geo | 0.55 | 0.7551 | 92.1 % | 0.912 | yes |
| geo | 0.60 | 0.7859 | 92.0 % | 0.921 | yes |
| geo | 0.65 | 0.8036 | 92.1 % | 0.931 | yes |
| geo | 0.70 | 0.8434 | 92.0 % | 0.940 | yes |
| geo | 0.75 | 0.8784 | 91.9 % | 0.950 | yes |
| geo | 0.80 | 0.8991 | 91.8 % | 0.960 | yes |
| geo | 0.85 | 0.9056 | 91.8 % | 0.970 | yes |
| geo | 0.90 | 0.9210 | 91.8 % | 0.980 | yes |
| geo | 0.95 | 0.9310 | 91.8 % | 0.990 | yes |
| geo | 1.00 | 0.9480 | 86.6 % | 1.000 | yes |

Notes: pure nRF (w=1) has the highest AUC but drops lnL agreement to 86.6 %;
w ≥ 0.5 and composite ≤ 1 are hard constraints; lnL agreement is a sanity check,
not a selector (Mantel permutation test is invalid for trees).

---

## 9. Tree-set validation

### 9.1 Parse / tip checks

Source: `phase1_trees.md` (2026-12-01 20:05) · root `trainingTrees/` ·
Open_Orthobench.

| check | value |
|---|---|
| folders with a parseable tree | **60** of 62 |
| parse failures | 0 |
| duplicate trees (same sha256) | 0 |
| usable tip count (10–200) | 60 |
| tips min / median / max | **11 / 27.0 / 125** |
| family-level split used by phase 6 | train 39 / dev 14 / test 7 = **60** |

Per-family tip counts and branch-length stats: see `phase1_trees.md` (60 rows,
sha256 recorded for reproducibility; tree files themselves are git-ignored).

### 9.2 Assembly + filters (pilot build)

Source: `build_training_trees.md` / `.json` (2026-12-01 20:05) ·
source Open_Orthobench (`davidemms/Open_Orthobench`, local copy `agent_b/data/`).

| item | value |
|---|---|
| proteome sources | 17 species (17 primary + 17 full) |
| tight trees available | 70 |
| filters | `min_tips` **10**, `max_tips` **200**, `min_expected_identity` **0.1** |
| usable families (identity ≥ 0.1) | **57** (pilot assembled: 57) |
| sequences / records | 350451 sequences across 17 species |
| excluded | **13** families |

Note: the **phase-6 training set is 60 families** (§6.6b) — the three families
RefOG021, RefOG063, RefOG069 fail the assembly identity filter but still have
trees under `trainingTrees/` and appear in the train split. The 57-family pilot
figure is the orthobench-filtered count, not the phase-6 count (see §11).

**13 excluded families** (all from `build_training_trees.json`):

| family | n_tips | expected identity | reason |
|---|---|---|---|
| RefOG002 | 21 | 0.0676 | identity < 0.1 |
| RefOG010 | 2 | — | 2 tips |
| RefOG011 | 97 | 0.0412 | identity < 0.1 |
| RefOG013 | 34 | 0.0051 | identity < 0.1 |
| RefOG021 | 125 | 0.0755 | identity < 0.1 *(has tree; in train split)* |
| RefOG053 | 19 | 0.0797 | identity < 0.1 |
| RefOG054 | 66 | 0.0585 | identity < 0.1 |
| RefOG057 | 22 | 0.0934 | identity < 0.1 |
| RefOG061 | 30 | 0.0834 | identity < 0.1 |
| RefOG063 | 53 | 0.0156 | identity < 0.1 *(has tree; in train split)* |
| RefOG064 | 21 | 0.0060 | identity < 0.1 |
| RefOG065 | 17 | 0.0576 | identity < 0.1 |
| RefOG069 | 31 | 0.0160 | identity < 0.1 *(has tree; in train split)* |

### 9.3 Tool versions

Source: `agent_b/results/tool_versions.txt` (2026-12-01 10:36, env `seqTools`).
Regenerate: `conda run -n seqTools python src/agent_b/evaluation/verify_tools.py`.

| tool | version | smoke test |
|---|---|---|
| mafft | **v7.526** (2024/Apr/26) | align 5 lines → OK |
| muscle | **5.3.linux64** | (read-only for Agent B) |
| trimAl | **v1.5.rev1** build[2025-11-25] | `-gappyout` → OK |
| iqtree2 | **2.4.0** (Linux x86_64, Feb 12 2025) | `LG+G -fast -alrt` → tree OK |
| bmge | BMGE.jar (env `share/bmge-1.12-1`) | trim 11→6 cols OK; CLI needs `-i -t -of` |
| java | OpenJDK **11.0.27** (2025-04-15) | OK |
| dendropy | 5.1.3 (python module) | **FAIL** `split_at_internal_edges` (API removed in v5; phase0 recorded workaround) |
| scikit-learn | 1.9.1 (python module) | GBR fit → OK |
| torch | **2.15.0+cu132** (python module) | CUDA OK (falls back to CPU) |
| transformers | 5.7.0 | ESM-2 loader (shared with Agent A) |
| pytest | **9.2.0** | OK |

---

## 9b. Tree-free proxy validation + the two-arm comparison (2026-12-08)

Three questions, one experiment set. All numbers come from
`agent_b/reports/proxy_validation.md` (machine-readable copy:
`agent_b/results/proxy_validation.json`).

### 9b.1 Can anything predict the trim outcome WITHOUT a generating tree?

**NO-GO.** A new MSA has no generating tree, so nothing about it can be
labelled at runtime — which is why the shipped rule abstains. Six rules were
tested, each judged by the realised Δ split-recovery it achieves on the DEV
families (family-clustered bootstrap CI; a rule that trims nothing scores 0.0):

| rule | dev Δ recovery | 95 % CI | AUC vs label |
|---|---|---|---|
| `max_self_consistency` (trimmed tree vs the untrimmed topology) | −0.0038 | [−0.0142, 0.0081] | — |
| `max_support_retention` (SH-aLRT-weighted split overlap) | −0.0013 | [−0.0135, 0.0124] | — |
| `min_seed_spread` (3-seed topology reproducibility) | −0.0321 | [−0.0659, −0.0005] | — |
| `max_lnl_under_baseline` (fixed-topology lnL under the untrimmed tree) | −0.0437 | [−0.0804, −0.0056] | — |
| `min_rcv_delta` (relative composition variability) | −0.0126 | [−0.0299, 0.0064] | — |
| shipped model, 13 observables | −0.0182 | [−0.0401, 0.0031] | 0.6039 |
| **proxy-augmented model** (13 observables + 7 proxies) | −0.0092 | [−0.0242, 0.0055] | **0.6883** |
| **per-case ORACLE** (needs the generating tree) | **+0.0354** | **[+0.0212, +0.0543]** | — |

Every tree-free rule is negative or indistinguishable from zero on dev, while
the oracle is clearly positive → **trimming is learnable only with tree
supervision**. The proxies do carry *some* signal (the proxy-augmented model
beats the shipped model's AUC, 0.688 vs 0.604) but not enough to make a trim
pay for itself. The pre-registered bar (dev Δ recovery > 0 with the CI not
entirely < 0, **and** AUC ≥ 0.70 or ≥ 50 % of the oracle headroom) is **not**
met → the runtime keeps answering `none`.

### 9b.2 Does trimming hurt, or does Agent A's alignment hurt?

Two arms, same 53 families × 2 replicates (106 records), same trees, same
candidates — only the alignment that gets trimmed differs:

| candidate | arm 1: Agent A's alignment | arm 2: the true simulated MSA |
|---|---|---|
| `bmge_default` | −0.0662 | **−0.1245** |
| `trimal_automated1` | −0.0482 | **−0.0797** |
| `trimal_gappyout` | −0.0106 | **−0.0180** |
| per-case oracle | **+0.0288** | +0.0144 |

Trimming the *more faithful* alignment is **worse** (arm 2 is worse on 35/53
families for BMGE, 34/53 for `-automated1`) and it **halves the oracle
headroom** (+0.0288 → +0.0144). The gap between the arms (−0.058 for BMGE) is
twice the entire headroom. So Agent A's alignment is not the problem — **the
trimmers are**: deleting 66–74 % of the columns of a good alignment removes
the informative ones, and the more faithful the alignment, the more it costs.

### 9b.3 A threshold that can actually fire (and why it is not shipped)

The shipped τ objective (`+1` correct trim, `+1` correct **skip**, `−2` wrong
trim) is symmetric, so it scores abstaining as highly as trimming and pushes
τ into the unreachable tail of the prediction distribution (measured: τ 0.12–0.15
against predictions of ±0.06 → 1–2 firings in 234 rows). A `tree_gain`
objective (`J(τ) = mean realised Δ recovery of the fired rows − λ·P(harmful
trim)`, λ chosen on dev) with **out-of-fold** threshold calibration was
implemented (`train.py --tau-objective tree_gain`, `--tau-lam`):

| policy | dev Δ recovery | nested-CV (train families) | held-out test (7 families) |
|---|---|---|---|
| shipped (`decision` objective) | — | 2.1 % trim rate, −0.0153 [−0.0228, −0.0057] | 24/504 rows (5 %), Δ rec **−0.0087** |
| `tree_gain` (OOF-calibrated) | −0.0075 | 36 % trim rate, −0.0071 [−0.0114, −0.0026] | 72/504 rows (14 %), Δ rec **−0.0073** |

The recalibrated rule fires much more often and still **loses** tree gain →
the pre-registered promotion bar (dev Δ recovery > 0, trim rate ≤ 20 %, τ
reachable) is **not** met → **the conservative policy stays shipped**
(`agent_b/policies/sim_trim_policy_2026-12-07_conservative.json` is its
snapshot); the recalibrated variant is kept as evidence in
`agent_b/reports/phase6_test_evaluation_tree_gain.md`.

### 9b.4 The Mantel statistic now uses its full range

`mantel_r` is signed ([−1, +1]), so the distance `1 − r` spans [0, 2]. The
composite used to clip it to 1, which made an **anti-correlated** distance
matrix (r = −1) indistinguishable from an uncorrelated one (r = 0). It is now
used as the modulus over its full interval: `d = (1 − r)/2` → r = +1 → 0,
r = 0 → 0.5, r = −1 → 1.0 (worst). On the current 60 families `mantel_r`
never goes negative (0.186 … 0.997), so the labels and every number above are
unchanged — the fix matters for other data, and it is pinned by a test
(`src/agent_b/tests/test_metrics.py`).

---

---

## 9c. Pfam test set — the full pipeline on 100 real families (2026-12-08)

**What was run:** 100 random Pfam families with ≥40 sequences (23,737 of the
30,007 qualify), each deduplicated by sequence (`seqkit rmdup -s -P`; an
independent scan of 60 families over 2.06 M sequences found **0** exact
duplicates) and sampled to ≤50 sequences (`seqkit sample2 -n 50`), then through
the **whole chain**: probe → metrics → **llama3 decides** (`--policy bali`: the
learned policy and the RAG context injected) → align → ESM-2 conservation
analysis → Agent B's trim decision → IQ-TREE tree. Source artefact:
`reports/pfam_testset_report.md`; examples: `reports/pfam_examples/`.

### 9c.1 Outcome — the whole chain ran on 100/100 families

| | |
|---|---|
| families | **100** (random, ≥40 sequences, ≤50 after sampling) |
| completed | **100 / 100** (100 %) — alignment, MSA, tree, `decision.json` for every one |
| trees | 100 × IQ-TREE 2 (`LG+G -fast -alrt 1000`), 50 taxa each, SH-aLRT support on 47 internal nodes |
| wall time (median / family) | 656 s — dominated by the LLM, see 9c.3 |
| the LLM's final word | **7** families (the learned-policy fallback closed the loop in **93**) |
| Agent B | **0 trimmed, 100 kept as is** — the tree-supervised rule abstains on every family without a tree |
| ESM-2 vs the alignment's conservation | mean r = **0.004** (the ESM disagrees with the alignment on real families) |

Final alignments: gap fraction mean **0.3679** (median 0.3543), identity mean
**0.3518**, alignment length mean 268 columns (median 191, max 1453),
SP 0.3488, CS 0.0544, conservation 0.2016. **86 of 100 families end above the
0.15 gap line** — the regime the LLM reacts to.

### 9c.2 The policy does NOT transfer from BAliBASE to Pfam

Same 100 cases, the pipeline's alignment vs the `mafft --auto` probe:

| | pipeline (LLM + learned policy) | `mafft --auto` baseline |
|---|---|---|
| gap fraction (mean) | 0.3679 | **0.3209** |
| identity (mean) | 0.3518 | **0.3554** |
| alignment length (mean) | 268 | **233** |

**The pipeline is WORSE on 74 / 100 families, identical on 22, better on 4**
(mean Δ gap **+0.0470**). The cause is visible in the decision log: the LLM
echoes the rule *"gap_fraction > 0.15 → switch tools"* and asks for **MUSCLE in
84 / 100 families**, and on these short-peptide families MUSCLE's alignment has
a **higher** gap fraction than MAFFT's. The learned policy was fitted on
BAliBASE (identity ~0.27-0.31, long sequences, reference SP/TC available); on
Pfam families with a median length of 114 aa and no reference at all, the
rule it generalises to ("the gap is too high, use a different aligner") is the
wrong reflex.

### 9c.3 The hardware limit that shaped the run

llama3 (8B, Q4_0) does not fit the T600's 4 GB VRAM → ollama splits it
50/50 CPU/GPU, and the prefill of the real ~3.6k-token prompt costs **60-75 s**
on the CPU half. Under contention (2 families in parallel) the **second** call
exceeded even a 300 s timeout → the pipeline fell back to the learned policy
("selection already executed") and closed the loop. Mean 1.7 LLM timeouts per
family; **93/100 families ended with the learned policy's decision**, 84 of
them carrying the LLM's first instruction ("switch to MUSCLE").

Measured facts behind the design decisions:
- 4 workers → 3 of the first 4 families **timed out** (the prefills contend) →
  2 workers is the right setting on this box;
- `--esm-analysis` on the CPU: 0.65 s/sequence → ~33 s per 50-sequence family
  (the GPU has no room for the 2.6 GB ESM-2 model next to llama3);
- the ESM-2 model is reloaded per family (a subprocess per family) → ~25 s of
  the 656 s median.

---

---

## 9c-bis. The evidence-driven prompt, re-measured on 30 Pfam families (2026-12-08)

The prompt no longer carries a hardcoded rule script; it carries **what
BAliBASE measured** (the aligner-quality table, the per-class table with the
margins, the class tree as readable rules at 78 %, the action tree at 53 %
stated as weak evidence) and the LLM decides.  The pipeline also stops when a
tool switch stops paying off (a *stopping* rule, not a quality claim).

30 Pfam families (the first 30 of the test set), isolated KB, 2 workers:

| | before (rule script) | after (the learned evidence) |
|---|---|---|
| completed | 30 / 30 | 30 / 30 |
| iterations per family | 4 – 10 | **2 – 3** |
| wall time per family (median) | 662 s | **389 s** (−41 %) |
| static prompt | 12 120 chars (~3 030 tok) | **10 106 chars (~2 526 tok)** |
| LLM timeouts (silent fallbacks) | 170 / 100 families | **0 / 30** |
| the LLM switches to MUSCLE | 84 / 100 | 29 / 30 (it cites the evidence) |
| the LLM's tool = the learned policy's tool | 99 % | **86 %** (25 / 29) |
| mean gap fraction | 0.4034 | **0.3554** |
| gap vs the `mafft --auto` probe | **+0.0470 (worse)** | **−0.0015 (never worse: 2 better, 28 identical, 0 worse)** |

Reading it honestly:

- The pipeline **no longer degrades** the gap observable relative to its own
  probe (it was +0.047 worse on the same families).  Most of that comes from
  the churn fix: the old loop ran 4-10 iterations, each a chance to end on a
  worse alignment, and each iteration cost an LLM call.
- The agreement with the learned policy fell from 99 % to 86 % — but the old 99 %
  was the LLM *following the script* (the script encodes the same reflex as the
  thresholds).  The 86 % is the LLM reproducing the learned decision **from the
  evidence alone**, with no rule script and no past-run context (the pilot's KB
  was empty).  That is the trade the round was made for.
- **The gap is not a quality criterion** (§9d), so "on par with the probe"
  means *not worse on that observable*, not "a better alignment".  Without a
  reference the quality question stays open — that is the proxy work of the next
  round.
- The pilot ran with an **isolated KB**, so Agent B had no policy to load
  (`knowledge/` holds both policies, and the isolated directory did not) → the
  trimmer was inert in the pilot and the pilot says nothing about it.

---

## 9d. The gap fraction is not an alignment-quality criterion (2026-12-08)

A pipeline that keeps "the alignment with the lowest gap fraction" looks
sensible and is wrong.  Measured on the **310 BAliBASE 3 cases** with at least
two aligner actions (`src/benchmark/gap_vs_sp.py` → `reports/gap_vs_sp.md`):

| | |
|---|---|
| the lowest-gap action **is** the highest-SP action | **9 / 310** (3 %) |
| mean SP when choosing by the gap | 0.7284 |
| mean SP when choosing by SP | **0.8806** |
| the cost of choosing by the gap | **+0.1522 SP** |
| mean gap of the lowest-gap action | 0.0436 |
| mean gap of the highest-SP action | **0.3847** |

The better alignment has roughly **nine times** the gap fraction of the
worst-looking one: trimming removes the gap columns *and* the signal in them,
so the gap fraction moves in the opposite direction to quality.

**Consequence.** No component may arbitrate between alignments by the gap
fraction — not the pipeline, not the LLM's decision, not the prompt.  The
arbiter has to be the **learned policy** (the thresholds, the class table and
the trees fitted on BAliBASE, see `04_models`), and the prompt has to say so
explicitly ("the gap fraction is NOT an alignment-quality score").  This is why
the earlier idea of "keep the lowest-gap alignment" was dropped: it would have
cost 0.15 SP on BAliBASE.

---

---

## 10. Planned statistics

Planned in `src/benchmark/PLAN.md` / `src/benchmark/README.md` (2026-11-27). Status as of
**2026-12-07**: four produced, one still open.

| planned item | expected artifact | status |
|---|---|---|
| Optuna parameter tuning (`opt_tune.py`) | `benchmark/results/optuna.db`, `best_params.json`, trial/importance table | **produced 2026-12-07** — pilot study: 10 trials × 6 cases, random sampler, bali3, all 10 COMPLETE. The tuner now passes `--policy learned`, i.e. it tunes the production loop (the old default `auto` resolves to the LLM path and timed out at 120 s/case). `optuna.db` / `best_params.json` are local (`results/` is git-ignored); best params + parameter importance are printed in `report.txt` §OPTUNA BEST PARAMS. Best: `max_iterations 22, tolerance 5.4e-4, patience 5, warm_start 0.66, esm_post if_bad, esm_alpha 3.31, esm_analysis true` (value 0.9888, mean TC 0.948); importance: esm_alpha 0.27, warm_start 0.25, tolerance 0.23, max_iterations 0.22, patience 0.02, esm_analysis 0.003, esm_post 0.001 |
| Metric-vs-SP correlations (`report.py --corr`) | correlation table (pearson r + p per metric) | **produced 2026-12-07** — `report.txt` §CORRELATION (n=194): identity r=0.540, sp_score r=0.473, conservation r=0.321 (all p<0.001); hill_q1 r=−0.109 and gap_fraction r=−0.074 (both n.s.) |
| Diversity-split section of `report.txt` | filled `=== DIVERSITY SPLIT ===` block | **filled 2026-12-07** — the header now carries a counts line (43 conserved / 151 diverse runs of 194); the conserved/diverse tables under it (mirrored in §4.2) were always present |
| Enumerated failed benchmark rows | list of the 16 failed cases | **produced 2026-12-07** — `report.txt` §FAILED RUNS lists all 16: 15 wall-clock timeouts + 1 MAFFT input error (`sup_063`, illegal character), every one on `pipeline`/`pipeline_llm` = the previous LLM loop |
| Nested-CV raw log for Agent B | standalone JSON/log with fold-level scores | **still not produced** (2026-12-07) — aggregate numbers live in `sim_trim_policy.json` (`cross_validation`, §6.6); producing it needs a nested-CV re-run |

---

## 11. Resolved contradictions

Newest source wins. Summary docs that still carry the old number are listed so
reviewers can spot them.

| quantity | correct (newest) | source | was stale in (fixed 2026-12-03) |
|---|---|---|---|
| per-case oracle headroom | **+0.0299** | `phase6_report.md` 2026-12-02 11:45 | PIPELINE_REPORT §3.4, README, HANDOFF, agent_b README, REVIEW_BRIEF (+0.0310) |
| Agent B family count | **60** usable (39+14+7) | `phase1_trees.md`, `phase6_report.md` | PIPELINE_REPORT §3.1/§3.5, README, HANDOFF, agent_b README, FlowChart (57) |
| learned-selection calls | **none 346/355** | `phase6_report.md` headline | REVIEW_BRIEF §5d (354/355) |
| SABRE learned-policy runtime | **7.7 s/case** | `report.txt` | REVIEW_BRIEF §6 partial row (13.8 s) — left as-is (brief self-declares the row partial) |
| leaderboard source of truth | `report.txt` 2026-12-01 | — | `benchmark/results/leaderboard.csv` (2026-11-28, 3 rows, n=9 SP 0.1473) — left as-is (raw data file) |

The three summary-doc drifts (oracle headroom, family count, selection calls)
were reconciled to phase6_report values on 2026-12-03.

---

## 12. Raw artifact index

| path | size / rows | contents |
|---|---|---|
| `benchmark/results/results.jsonl` | 231 KB, 210 rows | every leaderboard run (194 ok, 16 failed) |
| `benchmark/results/evaluate.json` | aggregate | §1 held-out means |
| `benchmark/results/evaluate.jsonl` | 76 rows | per-case decisions, oracle_sp |
| `benchmark/results/cv_policy.json` | 5 folds | §2.3 params + SPs |
| `benchmark/results/sweep.jsonl` | 1.9 MB, ~4 284 rows | every action × 310 train+dev cases |
| `benchmark/results/split.json` | group split | 233/77/76 case counts |
| `benchmark/results/labels.jsonl` | 4.6 MB | oracle labels (stripped for test) |
| `benchmark/results/features.jsonl` | 256 KB | input features |
| `benchmark/results/leaderboard.csv` | 3 rows | **stale — superseded by report.txt** |
| `benchmark/results/run_logs/` | 1 000+ files | per-run step logs |
| `agent_b/rag_store/trim_observations.jsonl` | 360 records | §6 tree metrics + labels |
| `agent_b/rag_store_sim/trim_observations.jsonl` | 106 records | §9b.2 the "ideal alignment" arm (local, git-ignored) |
| `agent_b/reports/phase6_*.md` | — | §6–§7 authoritative Agent B tables |
| `agent_b/reports/proxy_validation.md` | — | §9b.1 the tree-free proxy verdict (NO-GO) |
| `agent_b/reports/phase6_test_evaluation_tree_gain.md` | — | §9b.3 the recalibrated rule on the held-out test |
| `src/agent_b/evaluation/proxy_features.py`, `proxy_eval.py` | — | the tree-free proxies and their evaluation |
| `report.txt` | 152 lines | §4–§5 leaderboard + glossary, plus §FAILED RUNS (16), §DIVERSITY counts, §CORRELATION, §OPTUNA BEST PARAMS |

---

## Reproduce

```bash
# Agent A held-out
python src/benchmark/evaluate.py --workers 4
python src/benchmark/cv_policy.py --folds 5 --esm

# Leaderboard + every stats section (failed runs, diversity counts,
# correlations, optuna best params) — env: seqTools (has optuna)
python src/benchmark/report.py --corr

# Optuna pilot study that feeds §10 (10 trials x 6 cases, ~25 min;
# results/ is git-ignored, its summary lands in report.txt)
python src/benchmark/opt_tune.py --sampler random --trials 10 --n-cases 6 --dataset bali3

# Agent B (full workflow)
python src/agent_b/cli/run_workflow.py --all
# or read the committed reports: agent_b/reports/phase6_report.md, phase6_test_evaluation.md
```
