# MSA Pipeline — consolidated report

**Repo:** `IRSINGH27/AgenticAI_for_better_MSA` · **Branch:** `feat/agent-b-trimmer`
**Date:** 2026-12-02 · **Status:** Agent A frozen and shipped; Agent B (trimming) built,
trained and evaluated — its verdict on the data measured so far is *do not trim*.

This is the **single document** for the whole pipeline: what each agent does, what
it learned, every statistic we measured, and what remains open. Per-agent
details live in `agent_b/README.md` (Agent B) and Appendix A below (Agent A sprint)
and `REVIEW_BRIEF.md` (the reviewer's brief). For a presentation, use
**[SLIDE_STATS.md](SLIDE_STATS.md)** (per-agent tables, train/dev/test, glossary);
for every raw number, **[BENCHMARK_STATS.md](BENCHMARK_STATS.md)**.

---

## 1. The pipeline in one picture

```mermaid
flowchart TD
    subgraph AG["Agent A - aligner-chooser (frozen)"]
        A1["BAliBASE train+dev only<br/>SP/TC ground truth"] --> A2["sweep: every action scored"]
        A2 --> A3["learn_policy.py<br/>coordinate search on dev"]
        A3 --> A4["knowledge/bali_policy.json<br/>tool + parameters"]
        A4 --> A5["runtime: probe - select - run - accept"]
    end
    subgraph BG["Agent B - trimmer (tree-based, no BAliBASE)"]
        B1["real trees<br/>Open_Orthobench, 60 families"] --> B2["AliSim - scale - subsample"]
        B2 --> B3["Agent A aligns the simulated sequences"]
        B3 --> B4["13 candidate trims<br/>none / trimAl x2 / BMGE / ESM grid"]
        B4 --> B5["IQ-TREE 2 per candidate<br/>LG+G -fast -alrt 1000"]
        B5 --> B6["score vs the generating tree<br/>nRF | 1-mantel | composite = 0.8*nRF + 0.2*(1-mantel)/2"]
        B6 --> B7["labels better / similar / worse<br/>the tree decides - the lnL is reported"]
        B7 --> B8["thresholds learned on train families<br/>tau per candidate - nested CV"]
        B8 --> B9["knowledge/sim_trim_policy.json"]
        B9 --> B10["runtime: trim only if the predicted<br/>tree gain clears tau - else none"]
    end
    A5 --> B3
    B10 --> B5
    C1["held-out test: SP 0.9040 vs 0.8956<br/>oracle 0.9141 - regret 0.0102"] -.-> A5
    C2["held-out test: trims on 5% of rows<br/>d_recovery -0.0087"] -.-> B10
```

- **Agent A** = the **aligner-chooser**: picks the best tool *and* parameters for an
  input and produces one alignment. Frozen (`agent-a-frozen`).
- **Agent B** = the **trimmer**: decides whether and how to trim Agent A's alignment,
  judged by what happens to the **tree**. Never touches BAliBASE.

---

## 2. Agent A — the aligner-chooser

### 2.1 What it learned (from BAliBASE SP/TC ground truth)

| component | value | note |
|---|---|---|
| `default_tool` | `mafft:--auto` | the probe alignment |
| `id_cut` / `low_id_tool` | 0.45 → `muscle:align` | identity below 45 % ⇒ switch |
| `gap_cut` / `high_gap_tool` | 0.40 → `muscle:align` | gap above 40 % ⇒ switch |
| `hill_metric` / `hill_cut` | `hill_q1_avg` / **None** | Hill cutoffs were searched; none beat the identity/gap rules |
| `trim_gap`, `esm_gap` | **None** | trimming and ESM probing never paid on BAliBASE |
| class action table | ref11/12/30/50 → `muscle:align`; ref20 → `mafft:--auto`; ref40 → `mafft:--globalpair` | fitted on train families |
| decision trees | sequence-type tree (acc 0.78), action tree (acc 0.68, uses `m_hill_q1_avg`) | available in the `tree`/`class`/`learned`/`agree` override modes |

### 2.2 Held-out test (76 cases, never swept, no SP/TC ever seen)

| metric | policy | `mafft --auto` | delta |
|---|---|---|---|
| SP | **0.9040** | 0.8956 | **+0.0084** |
| TC | **0.6452** | 0.618 | +0.027 |
| W/T/L | | | 40 / 8 / 28 |
| steps per case | 1.92 | 1.00 | |
| runtime per case | 19.4 s | 1.7 s | |
| oracle ceiling | 0.9141 → regret **0.0102** | | |

Per class: ref11 **+0.0435**, ref50 +0.0110, ref20 +0.0073, ref12 +0.0001, ref40 −0.0037, ref30 −0.0104.
Final tool: `muscle:align` on 70/76 cases, `mafft:--auto` on 6.

### 2.3 Overfitting control

| check | result |
|---|---|
| test cases inside the supervision data (`sweep.jsonl`) | **0 of 76** |
| train ∩ dev ∩ test | empty (family-level group split) |
| oracle fields for test cases in `labels.jsonl` | 0 (stripped; `labels.py` no longer writes them) |
| 5-fold CV of the threshold selection | in-sample 0.8847 vs held-out 0.8845 → **selection-overfit gap +0.0001** |
| out-of-sample mode comparison | thresholds 0.8845, class 0.8840, tree 0.8802, always-muscle 0.8846 |
| threshold fit split | dev-only shipped (0.9040) vs train+dev refit (0.9032) → the smaller fit generalised slightly better |
| external dataset (SABRE, test-only, never trained on) | learned policy **= MUSCLE exactly** (SP 0.740 / TC 0.552) at 7.7 s/case vs the previous LLM loop's 204 s/case |

### 2.4 Measured action vocabulary (11 aligner actions, train+dev SP)

`muscle:align` 0.8846 · `muscle:super5` 0.8681 · `mafft:--auto|--op 2 --ep 0.123` 0.8672 ·
`mafft:--auto` 0.8643 · `mafft:--globalpair|--op 2 --ep 0.123` 0.8563 · `mafft:--globalpair` 0.8547 ·
`mafft:--localpair|--op 2 --ep 0.123` 0.8434 · `mafft:--localpair` 0.8431 ·
`mafft:--genafpair|--op 2 --ep 0.123` 0.8288 · `mafft:--genafpair` 0.8287 · `mafft:--retree 1` 0.8070

### 2.5 Speed work

| change | effect |
|---|---|
| persistent ESM batch worker (`src/benchmark/esm_batch.py`; Agent A's equivalent in `benchmark/`) | one model load per shard instead of per row; 22–95 s/row → ~12 s/case |
| length-sorted padded embedding batches, adaptive device | GPU only if it fits (a local ollama usually holds 2.9 GB of the 4 GB) |
| incremental column metrics in `refine_gaps` | BB20008 410 s → 76 s, and the SP delta improved (−0.021 → −0.007) |
| learning itself | 0.7 s (coordinate search over 310 cases) |

### 2.6 Bugs found and fixed (Agent A)

SP/TC residue anchoring for trimmed alignments · `refine_gaps` used to *rebuild* the
alignment from scratch (−0.785 SP) · ESM chunking off-by-two (BOS/EOS) crashed on
sequences > 1022 · strategy-only switches never fired · `--retree 1` silently
downgraded to `--auto` · the benchmark harness hid the policy behind
`MSA_KNOWLEDGE_DIR` · `sweep.py` spawned a process per row.

---

## 3. Agent B — the trimmer

### 3.1 What it does

1. **Real trees** (Open_Orthobench, 60 usable families: 10–200 tips, expected
   identity ≥ 0.10) → scaled/subset → **AliSim** (IQ-TREE 2, model LG, fixed seeds)
   → sequences → **Agent A** aligns them (frozen, `--policy learned`)
2. **13 candidate trims** are applied to Agent A's alignment: `none`,
   `trimal_gappyout`, `trimal_automated1`, `bmge_default`, and **9 ESM-threshold
   variants** `esm_trim_g{30,50,70}_q{10,25,40}` (the ESM trimmer's gap ×
   importance grid is *learned*, not hand-set)
3. each candidate's alignment → **IQ-TREE 2** (`-m LG+G -fast -alrt 1000`) → compared
   with the **generating tree** → label *better / similar / worse*
4. **thresholds learned from the tree outcomes**: a regressor per candidate predicts
   the tree delta from the observable features; a τ per candidate is learned on the
   train families (best separation of "tree got worse" from "fine or better", cost 2.0
   for a wrong trim, ties broken by the **realised tree gain**); the driving signal
   is selected on **dev**; the **test families are labelled only after the model is
   frozen and scored once**
5. at runtime: the candidate whose *predicted* tree delta clears its τ by the widest
   margin wins — otherwise the answer is `none`

### 3.2 The metric set (three metrics + diagnostics)

| metric | definition | direction | role |
|---|---|---|---|
| `nRF` | RF distance / (n−3) | 0 = same topology | composite component (weight **0.8**) |
| `1 − mantel` | 1 − Pearson r of the two trees' **patristic** distance matrices (inferred branch lengths kept) | 0 = same distances | composite component (weight 0.2) |
| `gap_fraction` | the share of cells that are gaps | lower = fewer gaps | **NOT a quality criterion** — on 310 BAliBASE cases the lowest-gap alignment is the best one in 3 % of cases and choosing by the gap costs **0.152 SP** (§8.1) |
| `composite` | **0.8·nRF + 0.2·(1−mantel)/2** | **0 = perfect**, bounded ≤ 1 | **decides the labels** |
| `split_recovery` | fraction of the reference's splits recovered | 1 = identical | headline outcome metric |
| `ARI` | chance-corrected bipartition overlap | 1 = identical | reported |
| `dlnl_site` | lnL(generating topology \| alignment) − lnL(… \| none), per site (`iqtree2 -te`) | > 0 = signal preserved | **reported only** |
| `deleted-column lnL` | lnL(untrimmed, all columns) − lnL(trimmed, retained columns) | negative = it deleted well-fitting columns | diagnostic |

**Why the composite is weighted and bounded:** both components live in [0,1] and the
weights sum to 1 → the composite can never exceed 1 (max observed 0.963) and is 0
only when *both* components are 0 ("perfect match"). The weight was hyper-tuned
(`src/agent_b/training/tune_composite.py`): swept w ∈ [0.5, 1.0] × {weighted sum,
weighted geometric}, scored by the AUC against the tree outcome.

| form | w | AUC vs tree outcome | lnL-verdict agreement | max composite |
|---|---|---|---|---|
| geo (old default) | 0.50 | 0.7468 | 92.1 % | 0.902 |
| sum | 0.60 | 0.9262 | 92.2 % | 0.926 |
| sum | 0.70 | 0.9314 | 92.2 % | 0.944 |
| **sum** | **0.80** | **0.9316** | **92.2 %** | **0.963** |
| sum | 0.95 | 0.9316 | 92.0 % | 0.991 |
| sum | 1.00 (pure nRF) | 0.9480 | 86.6 % | 1.000 |

The lnL agreement is **flat (~92 %) for every weight** → it is a *sanity check*,
not a selector (the Mantel permutation test is invalid for tree comparison —
Guillot & Rousset 2013).

### 3.3 Labels and the two verdicts

| candidate | labels (better/similar/worse) | Δ split recovery vs `none` | 95 % CI (cluster bootstrap) | Wilcoxon p | p (Holm) | deleted-column lnL |
|---|---|---|---|---|---|---|
| `bmge_default` | 71 / 56 / 233 | −0.0711 | [−0.0944, −0.0491] | 1.3e-07 | 3.8e-07 | −7055 |
| `trimal_automated1` | 96 / 37 / 227 | −0.0454 | [−0.0602, −0.0305] | 5.2e-07 | 1.0e-06 | −7058 |
| `trimal_gappyout` | 123 / 57 / 180 | −0.0123 | [−0.0190, −0.0058] | 9.5e-04 | 9.5e-04 | −4170 |
| 9 `esm_trim_*` variants | ~1 / ~359 / ~1 | ±0.0000 | [0, 0] | — | — | ~0 |

**The two metrics disagree on purpose.** Trimming moved the tree *closer* to the
reference in 71–123 cases per candidate — and in exactly those cases the
log-likelihood dropped (RefOG001 alone: −2079 nats of fit deleted). The trims
deleted the columns the model fits *best*. The tree-level composite is the verdict;
the lnL is the explanation.

### 3.4 The learned thresholds and what the agent does

- signal selected on dev: `d_recovery`; τ per candidate: `trimal_gappyout` 0.1497,
  `bmge_default` 0.1295, `trimal_automated1` 0.1187, the ESM variants ≈ 0 (their
  outcome models mostly cannot be fitted — they barely move the tree)
- **nested CV** over the train families (models *and* thresholds re-fitted per fold):
  trim rate **2.1 %**, Δ recovery **−0.0153** [−0.0228, −0.0057] → the few trims it
  does fire on are still harmful, so conservative is the right answer
- **held-out test** (7 families, 504 rows, scored once): trimmed 24 rows (5 %, all
  `esm_trim_g50_q40`), Δ recovery **−0.0087**; on the same families
  `bmge_default` is −0.0957 [−0.1622, −0.0436], p = 0.016
- **per-case oracle headroom +0.0299** Δ split recovery — real headroom, but not
  predictable from the observables (dev AUC 0.53 for "trimming helps")

### 3.5 Verdict

On this data **trimming does not help tree accuracy**, so the learned agent answers
*none* almost always — learned, not hard-coded. The two open threads: (i) the
subset where trimming helps is unpredictable from the current features (the ESM
per-column importance is the obvious enrichment); (ii) the pilot regime is
*ortholog* (identity 0.13–0.82), not the BAliBASE/SABRE regime (~0.27–0.31).

---

## 4. Benchmark report (same 10 cases for every method)

| method | dataset | n | SP | TC | sec/case |
|---|---|---|---|---|---|
| mafft | bali3 | 10 | 0.670 | 0.443 | 1.7 |
| muscle | bali3 | 10 | 0.728 | 0.529 | 1.5 |
| pipeline (previous LLM loop) | bali3 | 8 | 0.145 | 0.034 | 133.1 |
| **pipeline (learned policy)** | bali3 | 10 | **0.728** | **0.529** | **9.9** |
| pipeline (LLM + policy in prompt) | bali3 | 8 | 0.515 | 0.290 | 172.0 |
| mafft | sabre | 40 | 0.736 | 0.539 | 1.3 |
| muscle | sabre | 40 | 0.740 | 0.552 | 1.3 |
| **pipeline (learned policy)** | sabre | 40 | **0.740** | **0.552** | **7.7** |
| pipeline (previous LLM loop) | sabre | 28 | 0.651 | 0.443 | 204.0 |

The deterministic learned policy matches the best fixed aligner while the LLM loop
is both slower and worse. SABRE (SABMark v1.65-derived) is **test-only** — it
never entered the supervision data.

---

## 5. Statistics reference

| question | statistic | why |
|---|---|---|
| did a trim change the tree? | **split recovery** vs the generating tree (family-level means) | the tree is the ground truth |
| is the difference real? | **Wilcoxon signed-rank** (paired, family level) + **Holm** correction across candidates | paired, non-parametric, multiplicity-aware |
| how tight is it? | **cluster bootstrap** 95 % CI (resample *families*, average their replicates) | replicates are clustered |
| how big is the effect? | median paired difference, **rank-biserial** correlation, **sign dominance** | effect size next to the p-value |
| could we even see it? | **MDD** at 95 % power (per family count) | with 60 families: 0.0096–0.033 |
| what is the label mix? | **Wilson** 95 % intervals per class | proportions from few hundred rows |
| is there headroom? | **oracle** (per-case best candidate) + CI | the ceiling |
| did we overfit the *selection*? | **nested CV** (re-fit models and thresholds per fold) + the Agent A 5-fold CV gap | separates "learned" from "lucky" |
| is the composite sensible? | AUC against the tree outcome, weight sweep, boundedness check | the metric must track the outcome and stay in [0,1] |

**Unit of analysis = the family** in every statistic (replicates of one family are
clustered, so a per-record test would understate the standard errors).

---

## 6. Environment

- **`seqTools`** conda env (one env for everything): iqtree 2.4.0, bmge 1.12 (+JRE
  11), trimal 1.5, mafft 7.526, muscle 5.3, dendropy 5.1.3, scikit-learn 1.9.1,
  biopython 1.88, pytest 9.2, python 3.11.18, torch 2.15.0+cu132, transformers 5.7.0
- **`AI`** env: the ESM-2 model (torch 2.15+cu132, transformers 5.7.0)
- GPU: one T600 with 4 GB, shared with a local ollama → ESM-2 falls back to CPU
  (`MSA_ESM_DEVICE`); Agent B's LLM is called with `keep_alive: 0` so it is
  released right after each call, and a finished agent's model is unloaded
  (`src/agent_b/runtime/memory.py`)
- Local-only data (git-ignored): `agent_b/data/` (Open_Orthobench, 1.1 GB),
  `trainingTrees/` (85 MB of upstream trees), `backups/` (320 MB of KB backups),
  `agent_b/rag_store/` (training records)

---

## 7. Reproduce

```bash
# Agent A (frozen)
python src/benchmark/sweep.py --stage cheap
python src/benchmark/learn_policy.py --dataset bali3 --esm --thresholds-split dev
python src/benchmark/cv_policy.py --folds 5 --esm
python src/benchmark/evaluate.py --force --oracle --workers 8 --max-steps 4
python src/benchmark/order_study.py
python src/benchmark/bench_runner.py --dataset bali3 --method all --limit 10
python src/benchmark/report.py > report.txt

# Agent B
python src/agent_b/cli/run_workflow.py --all     # fetch → assemble → validate →
                                               # labels → train → labels-test →
                                               # evaluate → report
python src/agent_b/training/tune_composite.py --weight 0.8 --form sum
python src/agent_b/training/relabel.py --weight 0.8 --form sum
python src/agent_b/evaluation/verify_tools.py

# tests
python src/agent_a/tests/test_pipeline.py                  # 121 checks (Agent A)
conda run -n seqTools python -m pytest agent_b/tests -q   # 26 checks (Agent B)
```

---

## 8. Open items

1. **the real tree folder** — the pilot used Open_Orthobench; the tree folder you
   are providing goes to `trainingTrees/<family>/original_tree/<family>.nwk`
   (Phase 1 validation stops and asks if there are fewer than ~10 independent
   families)
2. ~~make the "trimming helps" subset predictable~~ — **answered 2026-12-08, the
   answer is no** (see §8.1): no *tree-free* signal predicts the tree-based
   outcome (best rule −0.0013 on dev against an oracle of +0.0354), and a
   threshold recalibrated to actually fire trims 14 % of the rows and still
   loses (−0.0073 on the held-out test). The ESM per-column importance is
   still worth adding, but it cannot be the whole answer: **a new MSA has no
   generating tree, so nothing about it can be labelled at runtime** — the
   rule's honest answer is `none`.
3. **a gentler ESM trimmer** — the 9 ESM candidates are degenerate (0–10 % of
   columns, tree barely moves); scoring them on *columns kept* rather than on the
   tree would make them learnable
4. **regime transfer** — repeat the pilot in the BAliBASE/SABRE regime (identity
   ~0.27–0.31) before generalising the verdict
5. **the composite weight** — w = 0.8 sits on a plateau (AUC 0.9316 for w ∈
   [0.75, 0.95] vs 0.9480 for pure nRF, which would drop the lnL-verdict
   agreement to 86.6 %)
6. Agent A leftovers: ref30 test regression (−0.0104; dev shows +0.044) and the
   `mafft --retree 1` action that the runner rejects

### 8.0 The full pipeline on 100 real Pfam families (2026-12-08)

100 random Pfam families (≥40 sequences → deduplicated with `seqkit rmdup` →
sampled to ≤50) were run through the **whole chain**: probe → metrics →
**llama3 decides** (`--policy bali`: the learned policy + the RAG context
injected) → align → ESM-2 conservation analysis → Agent B's trim decision →
IQ-TREE tree. **100/100 completed** — an alignment, a tree and a
`decision.json` for every family (`reports/pfam_testset_report.md`).

Three findings:

1. **The learned policy does not transfer from BAliBASE to Pfam.** The
   pipeline's alignments have a **higher** gap fraction than the `mafft --auto`
   probe (0.3679 vs 0.3209; worse on **74/100** families, mean Δ gap **+0.047**).
   The log shows why: the LLM echoes the rule *"gap_fraction > 0.15 → switch
   tools"* and asks for **MUSCLE in 84/100 families**, and on these
   short-peptide families (median length 114 aa) MUSCLE's alignment has a
   *higher* gap fraction than MAFFT's. The policy was fitted where a reference
   SP/TC existed; the rule it generalises to is the wrong reflex here.
2. **Agent B abstains on every family** (0 trimmed / 100 kept) — with no
   generating tree there is no evidence for trimming, exactly as the
   tree-supervised analysis predicted (§8.1).
3. **The LLM's prefill is the wall.** llama3 does not fit the T600's 4 GB
   VRAM → ollama splits it 50/50 CPU/GPU → the ~3.6k-token prompt costs
   60-75 s on the CPU half. Under contention the second call times out → the
   learned policy closes the loop (93/100 families); 4 workers made it worse
   (3 of the first 4 families timed out), 2 workers is right for this box.

### 8.0b. The evidence-driven prompt, re-measured (2026-12-08)

The decision engine no longer receives a hardcoded rule script; it receives
**what BAliBASE measured** and reasons from it.  On the same 30 Pfam families:
the iterations per family fell from 4-10 to **2-3**, the wall time from 662 s
to **389 s**, the LLM timeouts from 170 (per 100 families) to **0**, and the
pipeline no longer degrades the gap observable relative to its own probe
(+0.0470 → **−0.0015**).  The LLM now agrees with the learned policy's tool
in 86 % of the families (was 99 % — but the old 99 % was the LLM following the
script).  Details: `BENCHMARK_STATS §9c-bis`.

### 8.0c. SABRE: the decision engine on a dataset it never learned from (2026-12-16)

The same 40 SABRE cases, the same scorer, the decision engine against the
aligners and the learned policy (`src/benchmark/eval_sabre.py`):

| method | SP | TC | s/case |
|---|---|---|---|
| `mafft --auto` | 0.7356 | 0.5392 | 1.3 |
| `muscle:align` | 0.7401 | 0.5521 | 1.3 |
| the learned policy (no LLM) | 0.7465 | 0.5590 | 7.9 |
| **the decision engine (LLM)** | **0.7472** | **0.5605** | 190.4 |
| the previous LLM loop (2026-08) | 0.6513 | 0.4429 | 204.0 |

The decision engine is the **best of the four arms** and **+0.096 SP above the
old LLM loop**, which used to collapse here because its fallback *trimmed* the
alignment. It agreed with the learned policy on 39/40 cases and improved one.
The test-only guarantee held: the run used an isolated knowledge base and the
shipped one was asserted unchanged (2 780 experiments before and after).

### 8.1 Agent B — the trimming question, closed (2026-12-08)

Three experiments, all offline on the existing 60-family tree set:

| experiment | result | consequence |
|---|---|---|
| **tree-free proxy validation** (`src/agent_b/evaluation/proxy_eval.py`) | six rules (self-consistency, SH-aLRT support retention, 3-seed stability, fixed-topology lnL under the untrimmed tree, RCV, and a proxy-augmented model) all score ≤ 0 on dev; the per-case oracle is **+0.0354** [+0.0212, +0.0543] | **NO-GO**: trimming is learnable only with tree supervision. A new MSA has no generating tree → the runtime answer is `none` **by design** |
| **two-arm comparison** (Agent A's alignment vs the true simulated MSA, 53 families × 2 replicates) | trimming the *more faithful* alignment is worse (bmge −0.1245 vs −0.0662, worse on 35/53 families) and halves the oracle headroom (+0.0144 vs +0.0288) | the trimmers are the problem, not Agent A's alignment: deleting 66–74 % of the columns of a good alignment removes the informative ones |
| **reachable threshold** (`train.py --tau-objective tree_gain`, out-of-fold calibrated) | the shipped τ objective is symmetric and pushes τ out of reach (τ 0.12–0.15 vs predictions ±0.06 → 1–2 firings in 234 rows); the recalibrated rule fires on 14 % of the test rows and still loses (Δ rec −0.0073) | the promotion bar is not met → **the conservative policy stays shipped**; the recalibrated variant is kept as evidence (`agent_b/reports/phase6_test_evaluation_tree_gain.md`) |

Side effect: the composite now uses the Mantel statistic's **full signed
range** (`d = (1 − r)/2` instead of clipping `1 − r` at 1), so an
anti-correlated distance matrix is no longer indistinguishable from an
uncorrelated one. On the current families `mantel_r` never goes negative, so
every number in this report is unchanged.

---

### Appendix A — Agent A sprint record (full)

The Agent A sprint write-up, kept here so this file remains the single
document for the pipeline.

**Branch:** `feat/balibase-learned-policy`
**Status:** complete — learned policy ships, held-out test evaluated, benchmark report regenerated
**Last updated:** 2026-11-30

---

### 1. Objective

For **novel sequences there is no SP/TC** (no reference alignment exists), so every
runtime decision must come from *observable* signals mapped through behaviour learned
from BAliBASE. The sprint delivers that mapping, wires it into the pipeline runtime, and
measures it on a test split that was never used for learning.

---

### 2. What runs at runtime

| Mode | Flag | Behaviour |
|---|---|---|
| `auto` | `--policy auto` (default) | `bali` when `knowledge/bali_policy.json` exists, else `heuristic` |
| `bali` | `--policy bali` | learned policy injected into the LLM prompt (policy as context, LLM decides) |
| `learned` | `--policy learned` | policy decides alone — deterministic, no LLM, no ground truth |
| `heuristic` | `--policy heuristic` | original rules + LLM (unchanged baseline) |

Decision inputs are only things observable at runtime: `gap_fraction`, `identity`,
`conservation`, Hill numbers `hill_q0/q1/q2_avg`, and input features (nseqs, length
stats, entropy, k-mer Jaccard). SP/TC exist **only** at training time.

**The agent is an aligner-chooser.** It selects the best **tool + parameters** for the
input and produces one alignment: *probe → select → run → accept* (at most two
alignments). It does **not** refine, trim or use ESM — trimming and ESM refinement
belong to a separate agent, and this policy exports their training signal
(`trim.candidates`, `esm` band tables) so that agent learns from the same sweep
instead of re-running it.

Typical learned trace (BB11001, `--policy learned`):

```
[policy] policy: want muscle:align (id=0.200 gap=0.102 type=ref11)
  -> Switched to muscle with align
[policy] policy: gap=0.102 < accept 0.280
  -> Accepted
```

---

### 3. The learning pipeline

```bash
python src/benchmark/split.py     --dataset bali3       # group split: BB/BBS kept together
python src/benchmark/labels.py    --dataset bali3       # class labels (+ oracle, test rows excluded)
python src/benchmark/features.py   --dataset bali3       # input features + mafft probe
python src/benchmark/sweep.py     --stage cheap         # SP/TC for every action (train+dev only)
python src/benchmark/sweep.py     --stage esm --esm-cases 120   # ESM actions (GPU)
python src/benchmark/learn_policy.py --dataset bali3 --esm        # -> knowledge/bali_policy.json
python src/benchmark/order_study.py                    # where learned predictions may override
python src/benchmark/evaluate.py    --workers 8 --oracle           # held-out test, tools actually run
python src/benchmark/cv_policy.py    --folds 5 --esm                # overfitting check
python src/benchmark/report.py                             # -> report.txt
```

**Split:** train 233 / dev 77 / test 76 cases, group-split so a BBS variant never
straddles the boundary.

**Sweep coverage:** 310 cases (train+dev only), 4284 rows — 5 MAFFT variants, MUSCLE,
2 gentle trims × bases, ESM2, ESM post-refine, trim-after-ESM2.

**What the policy contains** (`knowledge/bali_policy.json`):

- `thresholds` — coordinate-searched on dev: `default_tool mafft:--auto`,
  `id_cut 0.45` → `muscle:align`, `gap_cut 0.40` → `muscle:align`,
  `trim_gap None`, `esm_gap None`, `hill_metric hill_q1_avg`, `hill_cut None`,
  `hill_tool esm2:local`
- `class_action_table` (train) — ref11/12/30/50 → `muscle:align`, ref20 →
  `mafft:--auto`, ref40 → `mafft:--globalpair`
- `sequence_type_tree` (train acc 0.78) and `action_tree` (train acc 0.68, uses
  `m_hill_q1_avg`) — available in the `tree`/`class`/`learned`/`agree` override modes
  and in the LLM prompt; the default `thresholds` mode beats them on dev
- `esm.probe_band` / `esm.post_band` — gap bands where ESM *measured* a positive
  delta-SP; both `None` (see §6)
- `actions` — the selectable vocabulary, measured on all 310 train+dev cases:
  `muscle:align` 0.8846, `muscle:super5` 0.8681, `mafft:--auto|--op 2 --ep 0.123`
  0.8672, `mafft:--auto` 0.8643, `mafft:--globalpair|--op 2 --ep 0.123` 0.8563,
  `mafft:--globalpair` 0.8547, `mafft:--localpair|…` 0.8434/0.8431,
  `mafft:--genafpair|…` 0.8288/0.8287, `mafft:--retree 1` 0.8070. The parameter
  variants win **30 % of cases** as the per-case best action and lift the oracle by
  **+0.0030** (0.8659 → 0.8689 on the same 130 cases)
- `trim.candidates` — measured trim deltas per (base × strategy), owned by the trim agent

---

### 4. Results

### Held-out test (76 cases, never swept, no SP/TC ever seen for them)

| Metric | Policy | `mafft --auto` | Delta |
|---|---|---|---|
| SP | **0.9040** | 0.8956 | **+0.0084** |
| TC | **0.6452** | 0.618 | +0.027 |
| W/T/L | | | 40 / 8 / 28 |
| steps per case | 1.92 | 1.00 | |
| runtime per case | 19.4 s | 1.7 s | |

- Oracle ceiling **0.9141** → regret **0.0102** (the policy captures ~55 % of the
  headroom over the fixed default)
- Per class: ref11 **+0.0435**, ref50 **+0.0110**, ref20 **+0.0073**, ref12 +0.0001,
  ref40 −0.0037, ref30 −0.0104
- Final tool choice: `muscle:align` on 70/76 cases, `mafft:--auto` on 6

### Benchmark report (`report.txt`, same 10 cases for every method)

| method | n | SP | TC | sec/case |
|---|---|---|---|---|
| mafft | 10 | 0.670 | 0.443 | 1.7 |
| muscle | 10 | 0.728 | 0.529 | 1.5 |
| pipeline (previous version) | 8 | 0.145 | 0.034 | 133.1 |
| **pipeline (learned policy, aligner-chooser)** | 10 | **0.728** | **0.529** | **9.9** |
| pipeline (LLM + policy in prompt) | 8 | 0.515 | 0.290 | 172.0 |

- The learned-policy pipeline matches the best fixed aligner (MUSCLE) in SP *and* TC,
  versus SP 0.145 / TC 0.034 for the previous LLM-driven pipeline — at ~5.7× less
  runtime than before.
- The **deterministic** learned policy also beats the LLM-assisted mode that gets the
  same policy in its prompt (0.728 vs 0.515 SP) at 7.4× less wall clock (23.2 s vs
  172.0 s per case) — the LLM loop adds cost and variance without adding accuracy.
- `n` < 10 for the two LLM-driven rows = cases that hit the 300 s timeout.

### Independent dataset: SABRE (SABMark v1.65) — TEST ONLY

`benchmark/data/bench1.0/sabre` is Edgar's compilation of **SABMark v1.65**
("consistent multiple alignments constructed from SABMARK v1.65"), shipped inside the
standard `bench.tar.gz` download — 423 cases with published qscore baselines for many
tools (the original SABMark site is dead; the HuggingFace port is pairwise-only and
cannot feed an MSA pipeline).

It is registered **test-only** in `src/benchmark/dataset_roles.py`: `split.py`, `sweep.py`
and `learn_policy.py` all refuse a test-only dataset, and a regression test asserts
that no test-only row appears in `sweep.jsonl` / `split.json` / `features.jsonl`, that
the shipped policy never references it, and that `labels.jsonl` carries no oracle
fields for held-out cases.

| SABRE (40 cases) | n | SP | TC | sec/case |
|---|---|---|---|---|
| mafft | 40 | 0.736 | 0.539 | 1.3 |
| muscle | 40 | 0.740 | 0.552 | 1.3 |
| **pipeline (learned policy, aligner-chooser)** | 40 | **0.740** | **0.552** | **7.7** |
| pipeline (previous LLM loop) | 28 | 0.651 | 0.443 | 204.0 |

Two things follow. (1) **The scorer is right on a second dataset**: our MUSCLE lands
on the published SABRE leaderboard (kalign2 0.740/0.565, mafft-linsi 0.734/0.542).
(2) **The learned policy generalises but does not beat the best fixed aligner** — on
SABRE it reproduces MUSCLE exactly, at ~6× the wall clock of running MUSCLE directly
(7.7 s vs 1.3 s) and **26× faster than the previous LLM loop** (7.7 s vs 204 s).
The +0.0084 SP on BAliBASE is "beats the default", not "beats the best aligner"; the
oracle (0.9141) shows the headroom the policy does not capture.

---

### 5. Overfitting control (the important part)

**No ground truth reaches the test split, by construction and by audit:**

| Check | Result |
|---|---|
| Test cases inside `sweep.jsonl` (the supervision source) | **0** of 76 |
| Test cases inside train ∪ dev | **0** (group split, no BBS straddling) |
| Test rows in `labels.jsonl` carrying `oracle_sp/oracle_tc/methods` | **0** (stripped, and `labels.py` no longer writes them for test cases) |
| `features.jsonl` test rows | input features + mafft probe only — no SP/TC |
| `evaluate.py` on test cases | runs the aligners live; probe metrics from the alignment, SP/TC computed *after* the decision, never fed back |

**Selection overfitting measured directly** (`src/benchmark/cv_policy.py`, 5-fold CV over
the 310 train+dev cases — fit the thresholds on 4 folds, score the fitted params on
the held-out fold):

```
mean in-sample SP      : 0.8847
mean held-out SP       : 0.8845
selection overfit gap  : +0.0001     <-- negligible
folds agree on         : id_cut 0.40-0.45, gap_cut 0.20-0.25, hill_cut None
```

**Mode comparison, out-of-sample** (each mode fitted on the fit folds, scored on the
held-out fold — the `order_study` comparison on dev is biased because the thresholds
are fitted *on dev* while the class table and the trees are fitted on train):

```
always_muscle : 0.8846
thresholds    : 0.8845
class         : 0.8840
tree          : 0.8802
```

All learned selectors land within 0.0006 of "always MUSCLE" → the default stays
`thresholds` (simplest, most conservative, and the CV shows it generalizes).

**Threshold robustness.** The folds pick *different* cut values (id_cut 0.40 vs 0.45,
gap_cut 0.20 vs 0.25 vs 0.40) and the held-out SP moves by ≲0.001 — the policy sits
on a plateau, not a knife edge.

**Dev-only vs train+dev refit, both scored on the test split:**

| Fit set | Test SP | Regret |
|---|---|---|
| dev only (77 cases) — **shipped** | **0.9040** | 0.0102 |
| train+dev (310 cases) | 0.9032 | 0.0109 |

The larger fit set did **not** help (it is slightly worse on test), which is the
expected signature of mild selection overfitting in the *larger* fit — so the
smaller, held-out dev fit is what ships. The flag
(`learn_policy.py --thresholds-split {dev,train+dev}`) is kept for future data.

---

### 6. What the data honestly says (and what the policy therefore does *not* do)

- **Hill-number cutoffs: learned, then inactive.** `hill_metric/hill_cut/hill_tool`
  are searched (grids sized to the observed hill_q1 range 1.04–6.08) and mirrored in
  runtime, but no Hill cutoff adds SP beyond the identity/gap rules — MUSCLE wins in
  every Hill segment and a Hill cut fires on ≤14/77 dev cases. Result:
  `hill_cut: None`. The trees still consume `m_hill_q1_avg`.
- **ESM probing: learned avoid.** ESM2 alignment loses in *every* gap band
  (mean delta −0.06 … −0.49) → `esm_gap: None`, `probe_band: None`.
- **ESM post-refinement: learned avoid.** The old implementation discarded the base
  alignment (de-novo NW, mean −0.785 SP, 0/101 wins); rewritten as a true
  base-preserving refinement it lands at −0.01 … −0.06 per band with no band of
  n ≥ 3 with a positive mean → `post_band: None`. The runtime now consults the
  learned band instead of a hardcoded `gap > 0.12` rule.
- **Trimming: never triggers.** Trim deltas are negative on every band →
  `trim_gap: None`; `-gappyout` stays the gentle default when trimming is asked for.
  The trim measurements are exported for the trim agent (owner: trim agent).
- **No observable-based selector beats "always MUSCLE".** With the full 11-action
  vocabulary and a band table fitted on train and scored on dev: gap×identity 0.8588,
  gap×id×hill 0.8596, **always-muscle 0.8594**, oracle 0.8739; the action tree is
  worse (accuracy 0.53, SP 0.880). The cases where `--auto` or a variant wins
  overlap the muscle-wins cases on every observable (gap, identity, conservation,
  Hill, nseqs). So the agent's remaining headroom (+0.0104 SP on test, oracle
  0.9143 vs policy 0.9040) is **not reachable from the observables we have** — the
  next lever is a richer feature set or the trim/ESM agent.
- The policy is deliberately conservative: probe with `mafft --auto`, switch to
  MUSCLE when identity or gap says so, otherwise accept.

---

### 7. Speed work (the sweep used to dominate the wall clock)

| Change | Effect |
|---|---|
| Persistent ESM batch worker (`src/benchmark/esm_batch.py`) — one model load per shard instead of one per row, ESM2 alignment reused for its trim | 22–95 s **per row** → ~12 s per case |
| Length-sorted padded embedding batches (`compute_residue_embeddings`) | one forward pass per batch instead of per sequence |
| Adaptive device: GPU only if it really fits (a local ollama usually holds ~2.9 GB, so ESM falls back to CPU with an OOM guard) | no more CUDA OOM crashes mid-sweep |
| Incremental column metrics in `refine_gaps` (only columns a move touches are rescored) | BB20008 410 s → 76 s, and the SP delta vs base improved (−0.021 → −0.007) |
| The learning itself | 0.7 s |

---

### 8. Bugs found and fixed along the way

- `sp_tc` scored trimmed alignments 0 because trimal deletes residues and indices
  were not anchored to the reference (22 cases affected)
- `refine_gaps` discarded the input alignment entirely (de-novo NW rebuild)
- ESM residue embeddings crashed on sequences >1022 residues (BOS/EOS off-by-two in
  the chunker) — 40 sweep rows lost
- Runtime only switched *tools*, never *strategies* (`mafft --auto → --localpair`
  never fired; state now tracks the current strategy)
- `esm_post` band statistics compared every row against `mafft --auto` instead of the
  row's own base
- The benchmark harness isolates `MSA_KNOWLEDGE_DIR`, which hid the policy — the
  bench was measuring the heuristic fallback instead of the learned policy
- `sweep.py` spawned a fresh process (and re-loaded ESM-2) per row

---

### 9. Open items (next sprint)

- ref30 test regression (−0.010 on test while dev shows +0.044) — investigate using
  dev only, never the test split
- ~~`mafft --retree 1` rows are identical to `--auto`~~ — fixed (`run_msa` now
  parses value-carrying strategies; rows re-measured, SP 0.8070)
- The other MAFFT strategies are **measured but rarely reachable**: on the held-out
  test the runtime only ever ran `mafft:--auto` and `muscle:align`;
  `--globalpair` / `--localpair` / `--genafpair` are reachable only via the class
  table (`ref40` → `--globalpair`), the trees, the LLM prompt or the heuristic
  refine cycle
- ESM post-refinement could still be made to pay if the refinement objective were
  aligned with the metric (it currently optimises embedding cohesion, not SP)

---

### 10. Agent B (trimming) — next agent

Agent A is frozen. Trimming + ESM refinement live in a separate package
(`agent_b/`), its own conda env (all tools in `seqTools`), its own LLM
(`qwen3.5:4b`, `keep_alive: 0`) and its own RAG store
(`agent_b/rag_store/`). Phases 0, 2, 4, 5 are done and Phase 3's metric layer is
implemented and tested — see `agent_b/reports/`.

**Agent B judges decisions on trees, never on BAliBASE:** simulated alignments on
real trees, then the candidate trimming strategies are scored by the resulting
tree — `nRF`, the Mantel *statistic* as a distance (`1 - r`, patristic distances
with the inferred branch lengths), the composite `0.8*nRF + 0.2*(1-mantel)/2` (0 = best),
ARI, split recovery, and the fixed-topology log-likelihood (`iqtree2 -te`) as the
**primary** signal, with better/similar/worse labels relative to the `none`
baseline (both signals must agree; the band is the seed-to-seed noise floor; no
Mantel p-value, which is invalid for trees).

**Final result (tree-based, Open_Orthobench, 60 families / 360 records / 13
candidates):** the thresholds are learned from the **tree outcomes**, and the
**tree-level composite decides** the labels while the log-likelihood is *reported*
(the two disagree in 71–123 cases per candidate: trimming moved the tree closer in
exactly those cases where it deleted the best-fitting columns). The composite is a
**weighted sum** `w·nRF + (1−w)·(1−mantel)/2` with **w = 0.8** (topology first),
hyper-tuned against the tree outcome (AUC 0.9316 vs 0.7468 for the old
unweighted geometric mean; bounded ≤ 1, max observed 0.963). The rule trims on
**2 %** of rows (nested CV) and **5 %** on the held-out test (7 families, 504 rows,
scored once). Per candidate vs `none`: `bmge_default` −0.0711 [−0.0944, −0.0491]
(Holm p = 3.8e-07), `trimal_automated1` −0.0454 (p = 1.0e-06), `trimal_gappyout`
−0.0123 (p = 9.5e-04); the MDD at 95 % power with 60 families is 0.0096–0.033. The
per-case oracle headroom is **+0.0299** recovery — real headroom, but not
predictable from the observables (dev AUC 0.53).

Everything runs from one command: `python src/agent_b/cli/run_workflow.py --all`
(fetch → assemble → validate → labels → train → labels-test → evaluate → report),
staged and resumable, with the test families labelled only after the model is
frozen. Agent B's branch: `feat/agent-b-trimmer`.

### 11. Reproduce

```bash
python src/benchmark/split.py --dataset bali3
python src/benchmark/features.py --dataset bali3
python src/benchmark/sweep.py --stage cheap
python src/benchmark/esm_batch.py --dataset bali3 --actions esm_post --cases 120 --warm
python src/benchmark/learn_policy.py --dataset bali3 --esm --thresholds-split dev
python src/benchmark/order_study.py
python src/benchmark/evaluate.py --force --oracle --workers 8 --max-steps 4
python src/benchmark/cv_policy.py --folds 5 --esm
python src/benchmark/bench_runner.py --dataset bali3 --method all --limit 10
python src/benchmark/report.py > report.txt
```

Runtime check:

```bash
python run_pipeline.py --policy learned benchmark/data/bench1.0/bali3/in/BB11001
python run_pipeline.py --policy bali   benchmark/data/bench1.0/bali3/in/BB11001
```

---

### 9. Document map

| document | content |
|---|---|
| **PIPELINE_REPORT.md** (this file) | the whole pipeline, both agents, every statistic |
| [README.md](README.md) | usage, layout, both agents |
| [agent_b/SPEC.md](agent_b/SPEC.md) | Agent B's brief and implementation status |
| [REVIEW_BRIEF.md](trash/docs/REVIEW_BRIEF.md) | reviewer brief: invariants, flaws, open questions |
| [HANDOFF.md](HANDOFF.md) | full project handoff / architecture |
| [FutureUpdates.md](trash/docs/FutureUpdates.md) | roadmap |
| [agent_b/README.md](agent_b/README.md) | Agent B operational doc |
| [agent_b/reports/](agent_b/reports/) | per-phase reports (tools, skeleton, metrics, ESM, phase 6) |
| [report.txt](report.txt) | the benchmark leaderboard |
| [ALIGNMENT_SCORING.md](trash/docs/ALIGNMENT_SCORING.md) | alignment-level and tree-level scoring |
| [FlowChart.md](FlowChart.md) | 10 mermaid diagrams of the pipeline |
