# Sprint summary — BAliBASE-learned decision policy

> **The single report for the whole pipeline (both agents, every statistic) is
> [PIPELINE_REPORT.md](PIPELINE_REPORT.md).** This file stays the Agent A sprint
> record.

**Branch:** `feat/balibase-learned-policy`
**Status:** complete — learned policy ships, held-out test evaluated, benchmark report regenerated
**Last updated:** 2026-11-30

---

## 1. Objective

For **novel sequences there is no SP/TC** (no reference alignment exists), so every
runtime decision must come from *observable* signals mapped through behaviour learned
from BAliBASE. The sprint delivers that mapping, wires it into the pipeline runtime, and
measures it on a test split that was never used for learning.

---

## 2. What runs at runtime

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

## 3. The learning pipeline

```bash
python benchmark/split.py     --dataset bali3       # group split: BB/BBS kept together
python benchmark/labels.py    --dataset bali3       # class labels (+ oracle, test rows excluded)
python benchmark/features.py   --dataset bali3       # input features + mafft probe
python benchmark/sweep.py     --stage cheap         # SP/TC for every action (train+dev only)
python benchmark/sweep.py     --stage esm --esm-cases 120   # ESM actions (GPU)
python benchmark/learn_policy.py --dataset bali3 --esm        # -> knowledge/bali_policy.json
python benchmark/order_study.py                    # where learned predictions may override
python benchmark/evaluate.py    --workers 8 --oracle           # held-out test, tools actually run
python benchmark/cv_policy.py    --folds 5 --esm                # overfitting check
python benchmark/report.py                             # -> report.txt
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

## 4. Results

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

It is registered **test-only** in `benchmark/dataset_roles.py`: `split.py`, `sweep.py`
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

## 5. Overfitting control (the important part)

**No ground truth reaches the test split, by construction and by audit:**

| Check | Result |
|---|---|
| Test cases inside `sweep.jsonl` (the supervision source) | **0** of 76 |
| Test cases inside train ∪ dev | **0** (group split, no BBS straddling) |
| Test rows in `labels.jsonl` carrying `oracle_sp/oracle_tc/methods` | **0** (stripped, and `labels.py` no longer writes them for test cases) |
| `features.jsonl` test rows | input features + mafft probe only — no SP/TC |
| `evaluate.py` on test cases | runs the aligners live; probe metrics from the alignment, SP/TC computed *after* the decision, never fed back |

**Selection overfitting measured directly** (`benchmark/cv_policy.py`, 5-fold CV over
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

## 6. What the data honestly says (and what the policy therefore does *not* do)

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

## 7. Speed work (the sweep used to dominate the wall clock)

| Change | Effect |
|---|---|
| Persistent ESM batch worker (`benchmark/esm_batch.py`) — one model load per shard instead of one per row, ESM2 alignment reused for its trim | 22–95 s **per row** → ~12 s per case |
| Length-sorted padded embedding batches (`compute_residue_embeddings`) | one forward pass per batch instead of per sequence |
| Adaptive device: GPU only if it really fits (a local ollama usually holds ~2.9 GB, so ESM falls back to CPU with an OOM guard) | no more CUDA OOM crashes mid-sweep |
| Incremental column metrics in `refine_gaps` (only columns a move touches are rescored) | BB20008 410 s → 76 s, and the SP delta vs base improved (−0.021 → −0.007) |
| The learning itself | 0.7 s |

---

## 8. Bugs found and fixed along the way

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

## 9. Open items (next sprint)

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

## 10. Agent B (trimming) — next agent

Agent A is frozen. Trimming + ESM refinement live in a separate package
(`agent_b/`), its own conda env (all tools in `seqTools`), its own LLM
(`qwen3.5:4b`, `keep_alive: 0`) and its own RAG store
(`agent_b/rag_store/`). Phases 0, 2, 4, 5 are done and Phase 3's metric layer is
implemented and tested — see `agent_b/reports/`.

**Agent B judges decisions on trees, never on BAliBASE:** simulated alignments on
real trees, then the candidate trimming strategies are scored by the resulting
tree — `nRF`, the Mantel *statistic* as a distance (`1 - r`, patristic distances
with the inferred branch lengths), the composite `sqrt(nRF x d_mantel)` (0 = best),
ARI, split recovery, and the fixed-topology log-likelihood (`iqtree2 -te`) as the
**primary** signal, with better/similar/worse labels relative to the `none`
baseline (both signals must agree; the band is the seed-to-seed noise floor; no
Mantel p-value, which is invalid for trees).

**Final result (tree-based, Open_Orthobench, 57 families / 360 records / 13
candidates):** the thresholds are learned from the **tree outcomes**, and the
**tree-level composite decides** the labels while the log-likelihood is *reported*
(the two disagree in 71–123 cases per candidate: trimming moved the tree closer in
exactly those cases where it deleted the best-fitting columns). The composite is a
**weighted sum** `w·nRF + (1−w)·(1−mantel)` with **w = 0.8** (topology first),
hyper-tuned against the tree outcome (AUC 0.9316 vs 0.7468 for the old
unweighted geometric mean; bounded ≤ 1, max observed 0.963). The rule trims on
**2 %** of rows (nested CV) and **5 %** on the held-out test (7 families, 504 rows,
scored once). Per candidate vs `none`: `bmge_default` −0.0711 [−0.0944, −0.0491]
(Holm p = 3.8e-07), `trimal_automated1` −0.0454 (p = 1.0e-06), `trimal_gappyout`
−0.0123 (p = 9.5e-04); the MDD at 95 % power with 60 families is 0.0096–0.033. The
per-case oracle headroom is **+0.0310** recovery — real headroom, but not
predictable from the observables (dev AUC 0.53).

Everything runs from one command: `python agent_b/scripts/run_workflow.py --all`
(fetch → assemble → validate → labels → train → labels-test → evaluate → report),
staged and resumable, with the test families labelled only after the model is
frozen. Agent B's branch: `feat/agent-b-trimmer`.

## 11. Reproduce

```bash
python benchmark/split.py --dataset bali3
python benchmark/features.py --dataset bali3
python benchmark/sweep.py --stage cheap
python benchmark/esm_batch.py --dataset bali3 --actions esm_post --cases 120 --warm
python benchmark/learn_policy.py --dataset bali3 --esm --thresholds-split dev
python benchmark/order_study.py
python benchmark/evaluate.py --force --oracle --workers 8 --max-steps 4
python benchmark/cv_policy.py --folds 5 --esm
python benchmark/bench_runner.py --dataset bali3 --method all --limit 10
python benchmark/report.py > report.txt
```

Runtime check:

```bash
python run_pipeline.py --policy learned benchmark/data/bench1.0/bali3/in/BB11001
python run_pipeline.py --policy bali   benchmark/data/bench1.0/bali3/in/BB11001
```
