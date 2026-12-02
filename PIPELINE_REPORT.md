# MSA Pipeline — consolidated report

**Repo:** `IRSINGH27/AgenticAI_for_better_MSA` · **Branch:** `feat/agent-b-trimmer`
**Date:** 2026-12-02 · **Status:** Agent A frozen and shipped; Agent B (trimming) built,
trained and evaluated — its verdict on the data measured so far is *do not trim*.

This is the **single document** for the whole pipeline: what each agent does, what
it learned, every statistic we measured, and what remains open. Per-agent
details live in `agent_b/README.md` (Agent B), `SPRINT_SUMMARY.md` (Agent A sprint)
and `REVIEW_BRIEF.md` (the reviewer's brief).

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
        B1["real trees<br/>Open_Orthobench, 57 families"] --> B2["AliSim - scale - subsample"]
        B2 --> B3["Agent A aligns the simulated sequences"]
        B3 --> B4["13 candidate trims<br/>none / trimAl x2 / BMGE / ESM grid"]
        B4 --> B5["IQ-TREE 2 per candidate<br/>LG+G -fast -alrt 1000"]
        B5 --> B6["score vs the generating tree<br/>nRF | 1-mantel | composite = 0.8*nRF + 0.2*(1-mantel)"]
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
| persistent ESM batch worker (`agent_b/scripts/esm_batch.py`; Agent A's equivalent in `benchmark/`) | one model load per shard instead of per row; 22–95 s/row → ~12 s/case |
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

1. **Real trees** (Open_Orthobench, 57 usable families: 10–200 tips, expected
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
| `composite` | **0.8·nRF + 0.2·(1−mantel)** | **0 = perfect**, bounded ≤ 1 | **decides the labels** |
| `split_recovery` | fraction of the reference's splits recovered | 1 = identical | headline outcome metric |
| `ARI` | chance-corrected bipartition overlap | 1 = identical | reported |
| `dlnl_site` | lnL(generating topology \| alignment) − lnL(… \| none), per site (`iqtree2 -te`) | > 0 = signal preserved | **reported only** |
| `deleted-column lnL` | lnL(untrimmed, all columns) − lnL(trimmed, retained columns) | negative = it deleted well-fitting columns | diagnostic |

**Why the composite is weighted and bounded:** both components live in [0,1] and the
weights sum to 1 → the composite can never exceed 1 (max observed 0.963) and is 0
only when *both* components are 0 ("perfect match"). The weight was hyper-tuned
(`agent_b/scripts/tune_composite.py`): swept w ∈ [0.5, 1.0] × {weighted sum,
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
- **per-case oracle headroom +0.0310** Δ split recovery — real headroom, but not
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
  (`agent_b/scripts/memory.py`)
- Local-only data (git-ignored): `agent_b/data/` (Open_Orthobench, 1.1 GB),
  `trainingTrees/` (85 MB of upstream trees), `backups/` (320 MB of KB backups),
  `agent_b/rag_store/` (training records)

---

## 7. Reproduce

```bash
# Agent A (frozen)
python benchmark/sweep.py --stage cheap
python benchmark/learn_policy.py --dataset bali3 --esm --thresholds-split dev
python benchmark/cv_policy.py --folds 5 --esm
python benchmark/evaluate.py --force --oracle --workers 8 --max-steps 4
python benchmark/order_study.py
python benchmark/bench_runner.py --dataset bali3 --method all --limit 10
python benchmark/report.py > report.txt

# Agent B
python agent_b/scripts/run_workflow.py --all     # fetch → assemble → validate →
                                               # labels → train → labels-test →
                                               # evaluate → report
python agent_b/scripts/tune_composite.py --weight 0.8 --form sum
python agent_b/scripts/relabel.py --weight 0.8 --form sum
python agent_b/scripts/verify_tools.py

# tests
python scripts/test_pipeline.py                  # 121 checks (Agent A)
conda run -n seqTools python -m pytest agent_b/tests -q   # 26 checks (Agent B)
```

---

## 8. Open items

1. **the real tree folder** — the pilot used Open_Orthobench; the tree folder you
   are providing goes to `trainingTrees/<family>/original_tree/<family>.nwk`
   (Phase 1 validation stops and asks if there are fewer than ~10 independent
   families)
2. **make the "trimming helps" subset predictable** — enrich the features with the
   ESM per-column importance (already computed per record) and re-test the
   predictability (currently dev AUC 0.53)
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

---

## 9. Document map

| document | content |
|---|---|
| **PIPELINE_REPORT.md** (this file) | the whole pipeline, both agents, every statistic |
| [README.md](README.md) | usage, layout, both agents |
| [SPRINT_SUMMARY.md](SPRINT_SUMMARY.md) | Agent A's sprint summary |
| [REVIEW_BRIEF.md](REVIEW_BRIEF.md) | reviewer brief: invariants, flaws, open questions |
| [HANDOFF.md](HANDOFF.md) | full project handoff / architecture |
| [FutureUpdates.md](FutureUpdates.md) | roadmap |
| [agent_b/README.md](agent_b/README.md) | Agent B operational doc |
| [agent_b/reports/](agent_b/reports/) | per-phase reports (tools, skeleton, metrics, ESM, phase 6) |
| [report.txt](report.txt) | the benchmark leaderboard |
| [ALIGNMENT_SCORING.md](ALIGNMENT_SCORING.md) | alignment-level and tree-level scoring |
| [FlowChart.md](FlowChart.md) | 10 mermaid diagrams of the pipeline |
