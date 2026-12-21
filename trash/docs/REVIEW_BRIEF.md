# Review brief — BAliBASE-learned MSA decision policy

> **The single report for the whole pipeline (both agents, every statistic) is
> [PIPELINE_REPORT.md](../../PIPELINE_REPORT.md).** This file is the reviewer's brief:
> invariants, likely flaws and the open questions.

**Purpose:** hand this to a reviewer (Claude) to find flaws, bugs and improvement
opportunities in the sprint's work. Everything below is verifiable in the repo —
paths, line numbers and commands are given so each claim can be checked, not taken
on faith.

**Repo:** `/home/user/AI` — branch `feat/balibase-learned-policy`
**Agent A is frozen** (aligner-chooser: select tool + parameters, one alignment).
Trimming and ESM refinement moved to **Agent B** (`agent_b/`, own env/store/LLM —
see the README section and `agent_b/reports/`). Review Agent A here; Agent B's
brief is `agent_b/SPEC.md`.
**Read also:** `PIPELINE_REPORT.md` (the single pipeline report), `README.md`,
`HANDOFF.md`, `report.txt` (benchmark report), `old.report` (previous version of it)

---

## 0. TL;DR of what was built

A pipeline that aligns *novel* sequences cannot use SP/TC (no reference exists), so
every runtime decision must come from observables mapped through behaviour learned
from BAliBASE. The sprint built that mapping, wired it into the runtime, and measured
it on a test split that never entered the training data.

| Claim | Number | Where verified |
|---|---|---|
| Learned policy vs `mafft --auto`, held-out test (76 cases) | SP 0.9040 vs 0.8956 (+0.0084), TC 0.6452 vs 0.618, W/T/L 40/8/28 | `benchmark/results/evaluate.json` |
| Oracle ceiling / regret | 0.9141 / 0.0102 | same (`--oracle`) |
| Selection overfitting (5-fold CV of the threshold search) | in-sample 0.8847 vs held-out 0.8845 → gap **+0.0001** | `src/benchmark/cv_policy.py` |
| Leakage | 0 of 76 test cases in `sweep.jsonl`; no oracle fields for test cases in `labels.jsonl` | audit in §5 |
| **SABRE (dataset never used in learning)** | policy SP 0.740 / TC 0.552 = **exactly MUSCLE**; mafft 0.736 / 0.539 | `report.txt`, §6 |
| Benchmark (bali3, 10 cases) | learned pipeline SP 0.728 / TC 0.529 vs previous pipeline 0.145 / 0.034 | `report.txt` |

---

## 1. Architecture map

```
run_pipeline.py                 CLI: --policy {auto,heuristic,bali,learned}
  └─ src/agent_a/runtime/pipeline_loop.py   run_pipeline()  (L151)  <- the loop
       ├─ src/agent_a/llm/ai_controller.py     LLM call (only in bali/heuristic mode)
       ├─ src/agent_a/runtime/learned_policy.py    the learned decision layer
       │    load_policy()        L36   reads MSA_BALI_POLICY or KNOWLEDGE_DIR/bali_policy.json
       │    policy_action()      L182  <- the SELECTION (tool + parameters), no LLM, no truth
       │    policy_block()        L127  <- policy -> LLM prompt (bali mode)
       │    classify_sequence_type() L77 / predict_action() L86  (trees)
       │    policy_thresholds()   L105  class_action() L110
       ├─ src/agent_a/core/extra_args.py        shared extra-args sanitiser (LLM + learned paths)
       ├─ src/agent_a/align/esm_analysis.py     refine_gaps() L225, run_esm_analysis() L466
       ├─ src/shared/protein_embeddings.py  compute_residue_embeddings() L193 (ESM-2)
       └─ src/agent_a/core/feature_extract.py    FEATURE_KEYS L14, PROBE_KEYS L21
              └─ src/agent_a/core/extended_metrics.py   compute_extended_metrics (gap/identity/hill)

src/benchmark/split.py        group split (BB/BBS together) -> results/split.json
src/benchmark/labels.py       class labels + qscore oracle (test rows carry NO oracle now)
src/benchmark/features.py     input features + mafft probe -> results/features.jsonl
src/benchmark/sweep.py        run every action, score SP/TC -> results/sweep.jsonl (train+dev only)
src/benchmark/esm_batch.py    persistent ESM worker (one model load per shard, reuses esm2 aln)
src/benchmark/learn_policy.py coordinate search (L216) + class table (L100) + trees (L274)
                         + esm band stats (L297) -> knowledge/bali_policy.json
src/benchmark/order_study.py  which learned layer may override the thresholds
src/benchmark/evaluate.py     held-out test harness (actually RUNS the tools) + oracle
src/benchmark/cv_policy.py    5-fold CV of the threshold selection (overfitting check)
src/benchmark/dataset_roles.py   TEST_ONLY_DATASETS (sabre) — a test-only dataset can
                             never be split, swept or learned from
src/benchmark/bench_runner.py benchmark harness (mafft / muscle / pipeline variants)
src/benchmark/report.py       renders report.txt
src/benchmark/sp_tc.py        SP/TC scorer (Q-score, TC), self-test at L167
```

### The learning artifact (`knowledge/bali_policy.json`)

```jsonc
{
  "thresholds": {          // coordinate-searched on the dev split (77 cases)
    "default_tool": "mafft:--auto",
    "id_cut": 0.45, "low_id_tool": "muscle:align",      // identity < 0.45 -> muscle
    "gap_cut": 0.40, "high_gap_tool": "muscle:align",   // gap      > 0.40 -> muscle
    "trim_gap": null, "trim_strategy": "-gappyout",      // trimming never pays
    "esm_gap": null,                                      // ESM2 probe never pays
    "hill_metric": "hill_q1_avg", "hill_cut": null,       // Hill cutoff never pays
    "hill_tool": "esm2:local"
  },
  "class_action_table": { /* ref11/12/30/50 -> muscle:align, ref20 -> mafft:--auto,
                             ref40 -> mafft:--globalpair (fit on train) */ },
  "sequence_type_tree": {...},   // 6 classes, train acc 0.78
  "action_tree": {...},          // 7 actions, train acc 0.68, uses m_hill_q1_avg
  "esm": {"probe_band": null, "post_band": null, "bands": {...}},
  "constraints": {"feature_names": FEATURE_KEYS, ...},
  "split": {"thresholds_fit": "dev", ...},
  "expected": {"dev_sp_mean": 0.8788, "dev_in_sample": false, ...}
}
```

### The runtime decision (`src/agent_a/runtime/learned_policy.py:182`, `policy_action`)

The agent is an **aligner-chooser**: it selects one (tool, parameters) and produces one
alignment. No refine, no trim, no ESM — those belong to the future trim/ESM agent, whose
training signal this policy exports (`trim.candidates`, `esm` bands).

1. thresholds layer: `identity < id_cut` → `low_id_tool`; `gap > gap_cut` → `high_gap_tool`;
   `hill_q1_avg > hill_cut` → `hill_tool`; then the override mode (`thresholds` = default,
   or `learned`/`tree`/`class`/`agree`). ESM-targeted selections are ignored.
2. switch when **tool, strategy or extra args** differ (state carries all three)
3. accept when `gap <= 0.7 * gap_cut` (the 0.7 factor is still a **hard-coded formula**)
4. terminal fallback: accept — the agent selects **once** (`state["selected"]`), so the
   runtime does probe → select → run → accept (at most two alignments)

---

## 2. What the reviewer should check first (highest value)

1. **Train/runtime mismatch in the threshold search.** `src/benchmark/learn_policy.py:139`
   `simulate()` models a **one-shot** decision (probe → pick tool → maybe trim), while the
   runtime `policy_action` is a **multi-step** loop (probe → switch → accept → trim →
   refine). The thresholds are therefore optimised against a simplified surrogate of
   the loop they will run in. Is the surrogate faithful? Which decisions does it miss?
   (`order_study.py:74` `sim()` does simulate the multi-step loop — so there are two
   different simulators in the repo; are they consistent?)
2. **Which MAFFT strategies can ever run?** The vocabulary is now measured and real:
   11 aligner actions on all 310 train+dev cases — `muscle:align` 0.8846, `mafft:--auto`
   0.8643, `--globalpair` 0.8547, `--localpair` 0.8431, `--genafpair` 0.8287,
   `--retree 1` 0.8070, plus the new parameter variants (`--op 2 --ep 0.123` on the
   four MAFFT algorithms, `muscle:super5`). The variants are a wash on average
   (win 39–54 of 130 paired cases, mean delta ≈ 0) but they win **30 % of cases** as
   the per-case best action, and they raise the oracle by **+0.0030**
   (0.8659 → 0.8689 on the same 130 cases).
3. **But no observable-based selector beats "always MUSCLE"** — with the full 11-action
   vocabulary and a band table fitted on train and scored on dev:
   gap×identity 0.8588, gap×id×hill 0.8596, always-muscle **0.8594**, oracle 0.8739
   (dev subset with complete variant coverage). The action tree is worse
   (dev accuracy 0.62, dev SP 0.865 vs 0.879 for always-muscle). The cases where
   `--auto`/a variant wins overlap the muscle-wins cases on every observable.
   **So the agent's remaining headroom (+0.0104 SP on test) is not reachable from the
   observables we have.** Is there any observable we are missing (per-column gap
   distribution, k-mer profile, secondary structure prediction, fold topology)? Or
   should the agent be framed as "best default + cheap probe" and the search moved to
   the trim/ESM agent?
4. **The policy is essentially "always MUSCLE".** On the held-out test it ends on
   `muscle:align` for 70/76 cases; on SABRE it is *byte-for-byte* the MUSCLE result.
   The +0.0084 SP over `mafft --auto` is therefore "beats the default", **not** "beats
   the best aligner". The oracle (0.9141) says headroom exists. What would make the
   policy actually beat MUSCLE — per-case trimming? the ESM refinement? the trees?
5. **Mode comparison may be biased.** `order_study.py` compares `thresholds` vs
   `tree`/`class`/`agree` on the *dev* split, but the thresholds were **fit on dev**
   while the trees/class table were fit on **train**. So the thresholds' dev score is
   in-sample and the alternatives' is out-of-sample — the comparison is biased
   *against* the tree/class modes. Re-run the mode comparison with cross-fitting
   (e.g. fit each mode's parameters on train, score on dev) before trusting
   "thresholds wins" (currently 0.8785 vs 0.8714 / 0.8549 / 0.8770).
6. **The shipped-policy choice was informed by the test split.** Two fit strategies
   were compared on the *test* set (dev-fit 0.9040 vs train+dev refit 0.9032) and the
   better one shipped. That is a (small, ~0.0008) adaptive use of the test set.
   Suggest a principled rule (e.g. always ship the dev-fit; or use nested CV) and
   check whether the difference is even outside noise — 76 cases × 1 SP unit is not
   precise.
7. **Grid design was informed by the data.** The Hill grid was sized after looking at
   the observed `hill_q1` range (1.04–6.08) and the id/gap grids were widened after
   seeing dev results. The grid is a hyper-parameter of the search and was chosen with
   dev knowledge — acceptable, but it means dev is not perfectly "untouched".
8. **Feature-vector duplication.** `src/agent_a/core/feature_extract.py:113 feature_vector()` and
   `src/benchmark/learn_policy.py:239 feature_vector()` build the same vector in two places;
   the tree JSON stores `constraints.feature_names`. Verify the three stay in sync
   (a mismatch silently degrades the trees).
9. **Duplicated constants.** `MAFFT_STRATEGIES` exists in both `src/agent_a/runtime/pipeline_loop.py:31`
   and `src/benchmark/evaluate.py:46`; the ESM-post gap threshold `ESM_POST_BAD_GAP = 0.12`
   in `pipeline_loop.py:39` is now overridden by the learned band in policy modes but
   still live in heuristic mode. Drift risk.
10. **The ESM probe path is untested offline.** `policy_action` step 3 can return
   `change_tool → esm2`, but `src/benchmark/evaluate.py:62 decision_to_kind()` returns
   `None` for esm2 (no GPU in the scoring loop) — so if a band ever appears, the
   offline harness silently scores it as "no action". The band is `None` today, so the
   path is dead — but it would fail silently if it ever woke up.

---

## 3. Suspected weak spots in the implementation (verify each)

- `src/agent_a/runtime/learned_policy.py:182` `policy_action` — the accept threshold
  `0.7 * gap_cut` is a magic constant; the *decision* it encodes ("accept when the
  alignment is good enough") is one of the most important runtime behaviours and it is
  not learned. It is also the only place where the accept behaviour differs between
  the runtime and `src/benchmark/learn_policy.py:139 simulate()` (which has no accept
  concept at all).
- `src/agent_a/runtime/pipeline_loop.py` — the warm-start seed now forces a tool-consistent
  strategy (a muscle tool with a mafft strategy used to look like a mismatch to the
  policy and caused a redundant re-alignment). Check whether the KB's stored
  `start.strategy` values are still meaningful under the new contract.
- `src/benchmark/learn_policy.py:139` `simulate()` — reads the *base* row's gap fraction and
  the *mafft probe* features for every case, while at runtime the gap/identity come from
  the *current* alignment (which may be MUSCLE's). A systematic train/runtime skew.
- `src/benchmark/sp_tc.py:38` `_map_to_ref` — residue indices are anchored to the reference
  by **greedy subsequence matching**; with internal indels this can mis-map residues
  and silently change SP. Check it against the published qscore values (§6 does exactly
  this on SABRE — and our numbers matched, so the mapping is sound *there*).
- `src/agent_a/align/esm_analysis.py:225` `refine_gaps` — optimises ESM **embedding cohesion**,
  not the metric we score with (SP). Measured result: it does not pay (−0.01…−0.06 SP
  per gap band). Is there a formulation that optimises something closer to SP without
  leaking ground truth?
- ~~`src/agent_a/runtime/pipeline_loop.py` `refine` handler — cycles MAFFT strategies
  heuristically even in `learned` mode~~ — **FIXED by the selection contract**: the
  learned agent no longer emits `refine`, the accept→refine override and the hidden
  auto-switch (which could force esm2) are heuristic-mode only, and the agent selects
  once (probe → select → run → accept, at most two alignments).
- `src/agent_a/runtime/pipeline_loop.py` `_rule_based_decision` / `_classify_problem` — still a
  second decision system, now used only by `heuristic` mode; `bali` mode mixes it with
  the LLM. Worth checking whether the heuristic rules should be expressed *through* the
  learned policy instead of beside it.
- ~~`src/benchmark/sweep.py` — the `--retree 1` action is rejected by `run_msa`~~ —
  **FIXED**: `src/agent_a/align/msa_runner.py` now splits value-carrying strategies
  (`--retree 1`) into two argv items instead of silently falling back to `--auto`.
  The 310 stale rows were purged and re-measured; `--retree 1` is now a genuinely
  different alignment (mean SP 0.8070 vs `--auto` 0.8643, `--globalpair` 0.8547,
  `--localpair` 0.8431, `--genafpair` 0.8287) and was added to the coordinate-search
  grid. Side effect: the fake duplicate used to make `ref20`'s class-table margin
  read +0.000 (a tie with `--auto`); with the real measurement the margin is +0.007.
  Note: `valid_strategies` still contains a bare `--retree` and `--fast` that nothing
  uses — dead options.
- `src/benchmark/learn_policy.py:297` `esm_band_stats` — bands are computed on `train + dev`, but
  ESM coverage is uneven (esm2: 120/310 cases, esm_post: 162/310). Bands with small n
  could flip with more data; the `n >= 3` rule is arbitrary.
- `src/shared/protein_embeddings.py:193` — embeddings are cached by FASTA hash with a single
  resident case; the cache key ignores `max_length`, and a mutated global `DEVICE`
  (OOM fallback at L~250) leaves the cache populated with tensors on the old device.
- `src/benchmark/esm_batch.py` — writes rows directly into `sweep.jsonl` while other
  processes may read it; `load_jsonl` tolerates malformed lines, so a torn line is
  silently dropped (acceptable, but it means "missing row" and "torn row" are
  indistinguishable).
- `src/benchmark/bench_runner.py:51` `bench_env()` — the benchmark isolates
  `MSA_KNOWLEDGE_DIR`, which hid the policy until an explicit `MSA_BALI_POLICY` was
  added. Any other env-var-based configuration has the same fragility.

---

## 4. Invariants — do not break these

1. **No ground truth at runtime.** `policy_action` may only read observables: gap,
   identity, conservation, Hill numbers, input features. Never SP/TC, never the
   reference alignment, never `labels.jsonl` oracle fields for the case being aligned.
2. **Test cases stay out of the supervision.** `sweep.jsonl` must contain train+dev
   cases only; `labels.py` must not write `oracle_sp/oracle_tc/methods` for test cases.
   A regression check should exist (there is none — see §7).
3. **The deterministic path stays LLM-free.** `--policy learned` must never call the
   LLM (it is the only mode whose numbers are reproducible).
4. **`knowledge/bali_policy.json` stays JSON-serialisable and schema-stable** — it is
   consumed by `src/agent_a/runtime/learned_policy.py` and by `benchmark/*`; no numpy scalars.
5. **`FEATURE_KEYS` order/content must stay in sync** across
   `src/agent_a/core/feature_extract.py:14`, `src/benchmark/learn_policy.py:239` and the policy JSON's
   `constraints.feature_names` (tree JSON is position-sensitive).
6. **Gentle trims only** (`-gappyout` / `-automated1`) — the policy must never request
   `-strict` / `-strictplus` / `-nogaps`.
7. **No destructive ESM refinement.** `refine_gaps` must keep the input alignment's
   records, names, order and per-sequence residue content (only gaps may move).
   `logs_learn/test_refine.py` checks exactly this.

---

## 5. Overfitting audit (already done — verify it, don't trust it)

| Check | Result |
|---|---|
| Test cases inside `sweep.jsonl` | 0 of 76 |
| train ∩ dev ∩ test | empty (group split keeps BB/BBS together) |
| Test rows in `labels.jsonl` with `oracle_sp/oracle_tc/methods` | 0 (520 fields stripped; `labels.py` no longer writes them) |
| `features.jsonl` test rows | input features + mafft probe only, no SP/TC |
| 5-fold CV of the threshold selection | in-sample 0.8847 vs held-out 0.8845 → gap +0.0001 |
| Folds agree on the thresholds | `id_cut` 0.40–0.45, `gap_cut` 0.20–0.25, `hill_cut` None |
| Threshold sensitivity | folds pick different cuts, held-out SP moves ≤0.001 (plateau, not knife edge) |
| dev-fit vs train+dev refit, scored on test | 0.9040 vs 0.9032 (both within noise; see §2.4) |

Reproduce: `python src/benchmark/cv_policy.py --folds 5 --esm`

---

## 5b. What Agent B inherits from Agent A

- `knowledge/bali_policy.json` → `trim.candidates` (measured trim SP deltas per
  base × strategy) and `esm` (band tables): the trimmer's training signal, so
  Agent B does not have to re-run the sweep
- `src/benchmark/dataset_roles.py` (`TEST_ONLY_DATASETS = {"sabre"}`) and
  `src/agent_a/tests/test_pipeline.py::test_test_only_datasets_never_leak_into_learning`:
  the guard + regression-test pattern Agent B copies for its own test families
- `src/benchmark/sp_tc.py`: the reference SP/TC implementation (Agent B does not need
  it — it scores trees, not alignments)

## 5c. Agent B's metric set (tree-based, and the Mantel caveat)

Agent B (the trimming agent) is judged **only on trees** — it never touches
BAliBASE. Its metric layer (`src/agent_b/core/tree_eval.py`):

- `nRF` = RF/(n-3); `d_mantel` = 1 - r over the two trees' **patristic**
  distance matrices (inferred branch lengths kept); `composite` =
  **sqrt(nRF x d_mantel)** (0 = best, geometric mean) plus `composite_strict`
  = max(...) because a geometric mean is 0 when either factor is 0
- `ARI`, `split_recovery`
- **primary signal**: `dlnl_site` = lnL(generating topology | alignment) per site
  vs the `none` baseline, from `iqtree2 -s aln -m LG+G -te ref_tree` — the two
  trees come from *different* alignments, so tree-distance metrics alone
  conflate "fewer sites" with "worse tree"
- labels (better/similar/worse) are baseline-relative and need **both** signals
  to agree for *better*; the band is the seed-to-seed noise floor
- **no Mantel p-value**: the permutation test is invalid for tree comparison
  (Guillot & Rousset 2013 — type-I error breaks down with phylogenetic
  autocorrelation; Lapointe & Legendre 1995 — too conservative for
  dendrograms). The *statistic* is used as a score; significance comes from the
  noise floor + paired bootstrap CIs.

## 5d. Agent B's final result (and what a reviewer should challenge)

57 Open_Orthobench families, 360 records, 13 candidates, everything tree-based;
thresholds learned from the tree outcomes (better/similar/worse vs the untrimmed
baseline), signal selected on dev, test families scored once.

- the learned rule selects **`none` on 346/355 cases**
- every trimmer that changes the tree is **significantly worse**:
  `bmge_default` −0.0711 [−0.0944, −0.0491] (Holm p = 3.8e-07),
  `trimal_automated1` −0.0454 (p = 1.0e-06), `trimal_gappyout` −0.0123
  (p = 9.5e-04); the 9 ESM-threshold variants never change the tree (0.000)
- MDD at 95 % power with 60 families: 0.0096–0.033 → the harmful effects are
  1.3–7× the detectable size, so this is a powered negative result
- held-out test (7 families, 504 rows, scored once): `none` everywhere; BMGE
  −0.0957 [−0.1622, −0.0436], p = 0.016
- per-case oracle headroom **+0.0299** split recovery

Points to challenge: (1) the regime is **ortholog** (identity 0.13-0.82), not the
BAliBASE/SABRE regime (~0.27-0.31) — the verdict may not transfer; (2) the
**per-site** log-likelihood is compared across alignments with different column
counts — the *total* lnL is the misleading normalisation (fewer sites => less
negative total), so per-site is the meaningful one and the deleted-column
decomposition makes it explicit; (3) the 9 ESM variants are all degenerate (they
remove 0-10 % of the columns and barely move the tree), so the "learned ESM
thresholds" are untested in practice — a gentler ESM rule, or one scored on
*columns kept* rather than on the tree, is the obvious next step; (4) the rule
that won on dev trims almost never — close to a hard-coded `none` — so a reviewer
should ask whether the observable features can carry *any* signal at all (dev AUC
0.53 for predicting "trimming helps"); (5) the label rule uses the seed-to-seed
noise floor, a *within-alignment* band — a family-level or cross-family band may
be preferable; (6) the weight **w = 0.8** is the owner's choice and sits on a
plateau (AUC 0.9316 for w in [0.75, 0.95], vs 0.9480 for pure nRF) — a reviewer
may prefer the simpler pure-topology metric, at the cost of the lnL-verdict
agreement dropping from 92 % to 86.6 %.

## 6. Independent dataset: SABRE (SABMark v1.65-derived) — TEST ONLY

The benchmark collection's `sabre` dataset is Edgar's compilation of **SABMark
v1.65** ("consistent multiple alignments constructed from SABMARK v1.65") — 423 cases,
plus published qscore values for many tools. The original SABMark site is dead and the
HuggingFace port is pairwise-only (not usable for an MSA pipeline), so `sabre` is the
SABMark-derived multiple-alignment benchmark available in this layout. It arrives with
the standard download (`src/benchmark/download_data.sh` → `bench.tar.gz`, 867 sabre
entries).

**It is registered as TEST-ONLY and cannot enter the learning path**
(`src/benchmark/dataset_roles.py`):

```python
TEST_ONLY_DATASETS = {"sabre"}          # may TEST the pipeline, never LEARN from it
def assert_learnable(dataset): ...      # SystemExit with a clear message
```

`split.py`, `sweep.py` and `learn_policy.py` all call `assert_learnable()` before
doing any work, so `--dataset sabre` is refused by the split, the sweep and the
learner. The regression test (§7) asserts the property continuously.

**Scorer cross-check** (our `sp_tc` vs the published qscore, same 40 cases):

| tool | published SP / TC | ours |
|---|---|---|
| mafft6.603linsi | 0.734 / 0.542 | — |
| mafft6.603ginsi | 0.712 / 0.498 | — |
| kalign2 | 0.740 / 0.565 | — |
| clw (T-Coffee) | 0.696 / 0.463 | — |
| fsa | 0.662 / 0.442 | — |
| **our `mafft --auto`** | — | **0.736 / 0.539** |
| **our `muscle:align`** | — | **0.740 / 0.552** |
| **our learned policy** | — | **0.740 / 0.552** (identical to muscle) |

Our MUSCLE lands on the published leaderboard values (kalign2 0.740/0.565) → the
scorer is sound on a second dataset.

**Pipeline results (40 SABRE cases; the previous LLM loop was still running
when this brief was written — its row is partial):**

| method | n | SP | TC | sec/case |
|---|---|---|---|---|
| mafft | 40 | 0.736 | 0.539 | 1.3 |
| muscle | 40 | 0.740 | 0.552 | 1.3 |
| **pipeline (learned policy)** | 40 | **0.740** | **0.552** | 13.8 |
| pipeline (previous LLM loop) | 6 | 0.758 | 0.566 | 126.0 |

Note the asymmetry: on BAliBASE the previous LLM loop *collapses* (SP 0.145, it trims
the alignment away — `aln_len` 210 vs muscle's 519), while on SABRE it is only mildly
suboptimal (0.758 vs muscle 0.740, and it trims too: `aln_len` 118 vs 214). So
"the old pipeline was broken" is a BAliBASE-specific observation — worth checking
what makes it trim so aggressively there (section 3, heuristic rules).

**This is the most important finding in this brief:** on a dataset that never
influenced learning, the learned policy *exactly reproduces the best fixed aligner*
and costs 10× more wall clock than running MUSCLE directly. The policy generalises
(no collapse), but it adds essentially nothing over "always use MUSCLE" — while the
bali3 oracle shows +0.010 SP of headroom that the policy does not capture.

Reproduce: `python src/benchmark/bench_runner.py --dataset sabre --method all --limit 40`

---

## 7. Gaps in the safety net (proposed additions)

- ~~No automated leakage regression test~~ — **now closed**: `src/agent_a/tests/test_pipeline.py`
  has `test_test_only_datasets_never_leak_into_learning()` (115 checks total, 0
  failures). It asserts: the guard refuses a test-only dataset; no test-only rows in
  `sweep.jsonl` / `split.json` / `features.jsonl`; no test-only reference in the
  shipped policy; and no oracle fields for held-out test cases in `labels.jsonl`.
  Still missing: a check that the policy JSON *schema* matches what the runtime
  expects, and one that `--policy learned` never calls the LLM.
- No test that the **policy JSON schema** matches what the runtime expects (a stale
  `knowledge/bali_policy.json` silently degrades to "no policy loaded" — there IS a
  fallback path for exactly that, which is why it can go unnoticed).
- No test that **`--policy learned` never calls the LLM**.
- `src/agent_a/tests/test_pipeline.py` has 108 checks, but none cover `policy_action`'s new
  Hill/strategy logic end-to-end (only ad-hoc scripts did).
- `src/benchmark/sp_tc.py` has a self-test (`_selftest`, L167) — good; but its coverage
  vs the published qscore values (see §6) is not automated.

---

## 8. Validation commands (run these before and after any change)

```bash
python src/agent_a/tests/test_pipeline.py                     # 108 checks
python src/benchmark/sp_tc.py --selftest                # scorer self-test
python src/benchmark/cv_policy.py --folds 5 --esm       # overfitting audit
python src/benchmark/evaluate.py --force --oracle --workers 8 --max-steps 4   # held-out test
python src/benchmark/order_study.py                     # which layer may override
python src/benchmark/report.py > report.txt             # benchmark report
python run_pipeline.py --policy learned benchmark/data/bench1.0/bali3/in/BB11001
python run_pipeline.py --policy bali    benchmark/data/bench1.0/bali3/in/BB11001
```

Runtime/environment notes: AI env python is
`/home/user/miniforge3/envs/AI/bin/python3`; a local **ollama** server usually holds
~2.9 GB of the 4 GB GPU, so ESM falls back to CPU (`MSA_ESM_DEVICE` overrides). The
benchmark harness isolates `MSA_KNOWLEDGE_DIR` and therefore needs `MSA_BALI_POLICY`
pointing at `knowledge/bali_policy.json` (see `src/benchmark/bench_runner.py:51`).

---

## 9. Concrete questions for the reviewer

1. Given §2.1–2.3, how would you redesign the learning so the runtime decision is
   optimised *as it actually runs* (multi-step) and so the policy can beat MUSCLE
   instead of matching it? Concretely: which signal would let it beat a single fixed
   aligner on BAliBASE (per-case trimming? hybrid mafft+muscle? ESM-guided refinement
   with a metric-aligned objective? a learned per-case model?).
2. Is the "always MUSCLE" policy actually *safe* to ship for novel families, or does
   the bali3 class table (ref20 → `mafft --auto`, ref40 → `--globalpair`) suggest a
   per-family decision that the thresholds layer throws away? Note `order_study`
   preferred thresholds over the class table — but with the in-sample bias of §2.3.
3. The accept rule `gap <= 0.7 * gap_cut` is unlearned. What would it take to learn it
   properly (and would learning it change the accept/switch balance on the held-out
   split)?
4. The ESM post-refinement optimises embedding cohesion but not SP. Suggest an
   objective that is reference-free yet correlates with SP (and an evaluation protocol
   that cannot leak ground truth).
5. What is the cheapest *independent* check that the policy generalises beyond
   BAliBASE? (SABRE gave "it matches MUSCLE" — is that the best available evidence?)
6. Which of the eight §3 weak spots are real bugs (as opposed to design choices), and
   what is the cheapest fix for each?

---

## 10. Known open items (from HANDOFF)

- ref30 test regression (−0.010 on test, +0.044 on dev) — investigate on dev only.
- ~~`mafft --retree 1` rows are identical to `--auto`~~ — **fixed**
  (`src/agent_a/align/msa_runner.py` now parses value-carrying strategies; the 310 rows were
  re-measured: SP 0.8070, genuinely distinct alignment, now in the search grid).
- ESM post-refinement could still pay if its objective were metric-aligned (§9.4).
- The mode comparison should be redone with cross-fitting (§2.3) before the
  `thresholds` default is treated as settled.
