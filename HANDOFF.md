# MSA AI Pipeline - Complete Project Handoff

> **The single report for the whole pipeline (both agents, every statistic) is
> [PIPELINE_REPORT.md](PIPELINE_REPORT.md).**

**Last Updated:** November 11, 2026 (v1.5)
**Project Location:** `/home/user/AI/`
**Status:** Ready for fresh full KB build — gentle trims only (indels kept), ESM threshold ignores gap&lt;0.10 bands, `esm_post=if_bad`, `build.sh` launcher (wipe or resume)

---

## 1. Project Goal

Build an **AI-powered iterative Multiple Sequence Alignment (MSA) pipeline** that:
- Runs MAFFT, MUSCLE, and trimal alignment tools from Python
- Uses a local LLM (Ollama) to make intelligent decisions about which tool/parameters to use
- Learns from past experiments via a RAG (Retrieval-Augmented Generation) layer
- Improves alignment quality over time by recommending strategies that worked
- Evaluates alignment quality using multiple metrics
- Detects and skips duplicate experiments
- Exports/imports knowledge for sharing
- Processes Pfam protein families to build a comprehensive knowledge base

---

## 2. Architecture

```
User FASTA File
       ↓
[run_pipeline.py] (entry point)
       ↓
[pipeline_loop.py] (orchestrator)
       ↓
   ┌───┴────┬─────────┬──────────┬──────────────┐
   ↓        ↓         ↓          ↓              ↓
[MAFFT]  [MUSCLE]  [trimal]  [ESM-2]   [compute_extended_metrics]
   ↓        ↓         ↓          ↓              ↓
   └───┬────┴─────────┴──────────┘              ↓
       ↓                                        ↓
[ai_controller.py] ←── [RAG context]            ↓
       ↓                                        ↓
[LLM via Ollama]                               ↓
       ↓                                        ↓
   Decision ←───── Convergence Tracker ←── Hill Numbers
       ↓
   Updates params
       ↓
[rag_store] saves to knowledge base
```

### Key Components

1. **Alignment Runners** (msa_runner, muscle_runner, trimal_runner, esm_aligner)
2. **Metrics Engine** (extended_metrics with Hill numbers)
3. **Convergence Tracker** (convergence)
4. **AI Decision Controller** (ai_controller)
5. **RAG Layer** (rag_store, rag_retrieve, rag_context, rag_advanced, embeddings)
6. **Protein Embeddings** (protein_embeddings — ESM-2 650M)
7. **Knowledge Base** (TOON files + sparse NumPy index)
8. **Visualization & Dashboard** (visualization, dashboard.py)
9. **Export/Import** (export_import)
10. **Feedback System** (feedback_system)
11. **Batch Builder** (build_knowledge.py — safe, signal-handled, timeout-enforced)

---

## 3. Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12 |
| Alignment | MAFFT v7.526, MUSCLE v5.3, trimal v1.5, ESM-2 (embedding-based) |
| LLM | Ollama (local) with llama3 model |
| LLM API | Custom `llm_core.py` (Ollama HTTP) |
| Package Manager | Conda (miniforge3) |
| Environments | `AI` (numpy/scipy/torch/transformers), `seqTools` (mafft/muscle/trimal) |
| Data Storage | TOON files + JSON configs + TF-IDF sparse NumPy index |
| Dependencies | numpy, scipy, torch, transformers, requests |

---

## 4. Folder Structure

```
/home/user/AI/
├── run_pipeline.py              # Entry point (CLI) with --warm-start-threshold
├── HANDOFF.md                   # This document
├── README.md                    # Project readme
├── FlowChart.md                 # Full Mermaid flowcharts (loop, decision engine, ESM, RAG, batch)
├── ALIGNMENT_SCORING.md         # Good/bad scoring reference (Hill, Shannon, thresholds)
├── ContactPairMapping.md        # Contact-pair mapping ideas (MI/attention, trim protection)
├── test.fasta                   # Test file (5 similar seqs)
├── test_variable.fasta          # Test file (8 diverse seqs, high gap)
├── setup.sh                     # Linux/Mac setup script
├── setup.bat                    # Windows setup script
├── scripts/
│   ├── __init__.py
│   ├── config.py                # Global config constants (CONDA_ENV, PROJECT_ROOT, paths)
│   ├── state.py                 # PipelineState container
│   ├── logger.py                # JSONL experiment logger
│   ├── msa_runner.py            # MAFFT wrapper (conda, --maxiterate clamped ≥1000)
│   ├── mafft_config.py          # MAFFT strategies/flags metadata
│   ├── muscle_runner.py         # MUSCLE v5 wrapper (-maxiters ≥1000, extra_args whitelist)
│   ├── trimal_runner.py         # trimal wrapper
│   ├── metrics.py               # Basic metrics
│   ├── extended_metrics.py      # sp_score, cs_score, conservation, gap_distribution, identity, Hill numbers
│   ├── convergence.py           # ConvergenceTracker
│   ├── ai_controller.py         # LLM decision logic + per-tool extra_args sanitization
│   ├── llm_core.py              # Ollama API wrapper (OLLAMA_TIMEOUT=120)
│   ├── embeddings.py            # TF-IDF (6-mers) + cosine similarity + fingerprint
│   ├── tfidf_sparse.py          # scipy.sparse TF-IDF index (build, query, save, load)
│   ├── toon_format.py           # TOON encoder/decoder (~670 lines, pure stdlib)
│   ├── protein_embeddings.py    # ESM-2 650M embedding + residue probability computation
│   ├── esm_aligner.py           # ESM-2 alignment (NW + embedding scoring)
│   ├── esm_analysis.py          # ESM conservation comparison, gap refinement, column report
│   ├── rag_store.py             # Save experiments (gzip append via subprocess)
│   ├── rag_retrieve.py          # Retrieve experiments (gzip -dc subprocess read)
│   ├── rag_context.py           # Build RAG context for LLM
│   ├── rag_advanced.py          # Confidence weighting, time decay, cross-validation
│   ├── knowledge_base.py        # MAFFT/trimal documentation
│   ├── feedback_system.py       # User rating (1-5 stars)
│   ├── export_import.py         # Knowledge base sharing (ZIP)
│   ├── visualization.py         # Dashboard, timeline, strategy stats
│   ├── format_tools.py          # Storage inspection commands
│   ├── clean_kb.py              # Knowledge base cleanup (dedupe/compress/backups)
│   ├── dashboard.py             # CLI dashboard tool
│   ├── pipeline_loop.py         # Main orchestrator (run_pipeline) + trim strategy picker
│   ├── build_knowledge.py       # Batch KB builder (safe, gzip resume sidecar)
│   ├── pfamSep.py               # Pfam FASTA splitter
│   ├── test_pipeline.py         # Test suite (~30 tests)
│   ├── run_from_file.py         # Test runner for specific FASTA
│   └── test_decision.py         # Pre-existing
├── envs/
│   ├── seqTools.yml             # Conda env for alignment tools (mafft, muscle, trimal)
│   └── ai.yml                   # Conda env for Python deps (numpy, scipy, torch, transformers)
├── knowledge/                   # Knowledge base (all data stored as .gz via gzip subprocess)
│   ├── experiments.jsonl.gz     # All experiment records (append-only gzip members)
│   ├── strategy_stats.toon.gz   # Per-strategy success rates (TOON tabular, gzipped)
│   ├── processed_families.txt.gz # Batch builder resume sidecar
│   ├── tfidf_index.npz          # scipy sparse CSR matrix
│   ├── tfidf_index_vocab.json   # term→index mapping + experiment_ids
│   ├── user_feedback.json       # User ratings
│   └── external_knowledge.json  # Custom knowledge entries
├── data/
│   ├── pfam/
│   │   ├── families/            # 30,007 family .faa files (11GB)
│   │   └── sample/              # 50 random families for testing
│   ├── Pfam-A.fasta             # Original Pfam dataset (13GB, archived)
│   └── README.txt               # Data placement instructions
├── models/
│   ├── models--facebook--esm2_t33_650M_UR50D/  # ESM-2 650M model (2.5GB)
│   └── README.txt               # Model placement instructions
├── logs/                        # Build logs and experiment logs
│   ├── batch_knowledge.log      # Batch builder log
│   └── <exp_id>.jsonl           # Per-experiment logs
├── trash/                       # Deprecated scripts
│   ├── process_uniref.py
│   ├── check_uniref_download.sh
│   ├── run_from_file.py
│   ├── test_decision.py
│   ├── test_ollama.py
│   ├── config.py
│   ├── state.py
│   └── HANDOFF_FINAL.md
├── FutureUpdates.md             # Implementation roadmap
└── .gitignore                   # Excludes data/, models/, __pycache__/, *.fasta
```

---

## 5. Files Created/Modified

### Created (all in `/home/user/AI/scripts/`)

| File | Purpose |
|------|---------|
| msa_runner.py | MAFFT via conda |
| muscle_runner.py | MUSCLE v5 via conda (with ensemble, diversified, stratified, maxcc) |
| trimal_runner.py | trimal via conda |
| metrics.py | Basic metrics (gap_fraction, length) |
| extended_metrics.py | sp_score, cs_score, conservation, gap_distribution, identity, Hill numbers |
| convergence.py | ConvergenceTracker class |
| ai_controller.py | LLM decision controller (supports MAFFT/MUSCLE/ESM-2) |
| llm_core.py | Ollama API (pre-existing, slightly modified) |
| embeddings.py | TF-IDF (6-mers) + cosine similarity + fingerprint |
| protein_embeddings.py | ESM-2 650M embedding computation |
| esm_aligner.py | ESM-2 alignment (NW with embedding scoring) |
| rag_store.py | Store experiments (with TF-IDF, fingerprint, duplicate detection) |
| rag_retrieve.py | Retrieve relevant experiments (sparse search + warm start) |
| rag_context.py | Build RAG context string |
| rag_advanced.py | Confidence weighting, time decay, cross-validation |
| knowledge_base.py | MAFFT/trimal docs for context |
| feedback_system.py | User ratings + strategy weight adjustment |
| export_import.py | ZIP-based knowledge sharing |
| visualization.py | Dashboard, timeline, strategy performance |
| dashboard.py | CLI tool for all commands |
| pipeline_loop.py | Main orchestrator |
| build_knowledge.py | Batch KB builder (safe, signal handling, timeout enforcement) |
| pfamSep.py | Pfam FASTA splitter |
| test_pipeline.py | Test suite |
| logger.py | JSONL logger |
| config.py | Constants |
| state.py | State container |
| mafft_config.py | MAFFT metadata |

### Modified

- `run_pipeline.py` (root) - Now accepts FASTA file as CLI arg, with argparse

---

## 6. Completed Work

### Core Pipeline
- MAFFT integration (--auto, --localpair, --globalpair, --retree, --fast, --genafpair)
- MUSCLE v5 integration (align, progressive, super5, diversified, stratified, maxcc, perm, perturb, replicates)
- trimal integration (gentle only: `-gappyout`, `-automated1` — validated against trimAl v1.5; aggressive modes banned to keep indels)
- ESM-2 integration (embedding-based alignment via Needleman-Wunsch + star strategy)
- Iterative loop with convergence tracking
- Auto-trim fallback when MAFFT can't improve (overrides accept if gap > 0.15)
- Auto-switch cycles through 3 tools: mafft ↔ muscle ↔ esm2
- CLI entry point: `python run_pipeline.py <fasta> -n 5`

### Metrics
- Basic: gap_fraction, alignment_length, avg_sequence_length
- Extended: sp_score, cs_score, conservation, gap_distribution, identity
- Hill numbers: hill_q0_avg (richness), hill_q1_avg (true diversity), hill_q2_avg (inverse Simpson)
- Column report: problematic columns with high diversity or many gaps
- All metrics in `extended_metrics.compute_extended_metrics()`

### AI Controller
- Knows about MAFFT, MUSCLE, trimal, ESM-2
- Actions: accept, refine, trim, change_tool, change_strategy, stop
- LLM prompt includes Hill number metrics + column report
- ESM-2 decision rules: "hill_q1_avg > 10 → consider esm2", "identity < 0.2 AND gap > 0.25 → use esm2"
- Validates and retries on bad JSON
- Safety override: refuses accept if gap > 0.15

### RAG Layer
- Stores experiments with TF-IDF embeddings
- Stores sequence fingerprints (nucleotide/protein)
- Sparse TF-IDF cosine search via scipy (replaces Jaccard)
- Warm start: detects similar experiments and passes action history to LLM
- Duplicate detection (>70% similarity skips)
- Strategy stats (success/failure rates)
- Failure lessons (what NOT to do)
- External knowledge (MAFFT/trimal docs)
- Confidence weighting (high/medium/low)
- Time decay (older experiments weighted less)
- Cross-validation (test accuracy)
- Feedback integration (user ratings adjust weights)
- TOON format for LLM-readable storage
- Auto-fallback readers (TOON → JSONL/JSON)
- **ESM gap-band learning (NEW)**: `actions_tried[].tool` recorded; probe rule tries esm2 once when gap ∈ [0.12, 0.40] (unlimited seqs); `esm_gap_stats.toon.gz` tracks per-band n/success/avg Δgap; learned threshold = lowest band with **lo ≥ 0.10**, n≥3, ≥50% success (else 0.25) — bands lo&lt;0.10 ignored so thr never becomes 0; drives `_rule_based_decision` + one LLM hint; dashboard `ESM-2 BY GAP BAND`
- **ESM post-correction + warm-start seeding (NEW)**: `esm_post=if_bad` everywhere (build + CLI default) — refine only when gap>0.12 and band advice≠AVOID (empty stats→explore so bad gaps still teach; never on good gaps — too slow otherwise); `esm_post_stats.toon.gz` + `get_esm_post_advice`; records store `esm_post_applied`/`esm_gap_before`/`esm_gap_after`; warm match seeds `current_params` from `derive_warm_plan` (start tool/strategy, avoid trims, direct-esm flag) and LLM context includes per-action `tool`

### Batch Builder (NEW)
- Safe signal handling (SIGINT/SIGTERM for graceful shutdown)
- Timeout enforcement (kills stuck pipelines after timeout)
- Child process cleanup (kills mafft/muscle/trimal subprocesses)
- Resume support via gzip sidecar (`knowledge/processed_families.txt.gz`, one gzip member per family)
- Min sequences filter (skips families with < N sequences)
- Dry-run mode (preview families without processing)
- Progress logging with ETA

### Gzip Knowledge Storage (NEW)
- All experiment data stored as `experiments.jsonl.gz` — append-only, one gzip member per record
- Writes: `subprocess.run(["gzip", "-c"], input=..., stdout=file)` piped from Python
- Reads: `subprocess.run(["gzip", "-dc", path])` stdout piped into Python parser
- Same pattern for `strategy_stats.toon.gz` and `processed_families.txt.gz`
- Single canonical store (no plain/TOON shadowing; stale-gz priority bug fixed)

### ESM Post-Alignment Analysis (NEW)
- `esm_analysis.py`: per-residue probability distributions via ESM-2 MLM head
- Compares ESM conservation vs observed Hill q1 per column (Pearson correlation)
- Misaligned column detection (ESM conserved but alignment diverse)
- Optional gap refinement with position-specific penalties: `gap_open * (1 + alpha * conservation)`
- CLI: `--esm-analysis`, `--esm-refine-gaps`, `--esm-alpha` (default 2.0)
- Human-readable column report including last column

### Decision Hardening (NEW)
- Rule-based decision layer (`_rule_based_decision`) skips LLM for obvious cases
- Metrics echo validation (`_check_metrics_echo`) catches LLM hallucinated metrics
- Per-tool `extra_args` sanitization (`_sanitize_extra_args`) — MAFFT flags can never reach muscle
- MUSCLE `extra_args` whitelisted against real v5 flags; runner double-filters as defense-in-depth
- `change_tool` clears `extra_args` (no cross-tool flag leakage)
- Trimal **gentle-only** rotation: `_pick_trim_strategy` cycles `-gappyout` → `-automated1` only; `-strict`/`-strictplus`/`-nogaps` rejected everywhere (rule, LLM sanitize, runner) — they delete gap/indel columns
- MUSCLE `-maxiters` clamped to ≥1000 (passed after input file; muscle 5.3 may report "not used")
- MAFFT `--maxiterate` clamped to ≥1000 in `msa_runner.py`

### Pfam Data Processing
- Split Pfam-A.fasta (13GB, 63.8M seqs) into 30,007 family .faa files
- Large families capped at 8000 sequences during processing
- Sorted by size ascending for efficient processing

### Tooling
- Dashboard (`python dashboard.py --dashboard`)
- Strategy performance (`--strategies`)
- Learning timeline (`--timeline`)
- Cross-validation (`--validate`)
- Report generation (`--report`)
- Export/import knowledge (`--export`, `--import`)
- Feedback (`--feedback <exp_id>`)
- Clean old experiments (`--clean 10`)
- Format info (`--format-info`)
- Migrate to TOON (`--migrate-to-toon`)
- Sparse index info (`--sparse-info`)
- LLM context preview (`--toon-context`)
- Compare formats (`--compare-formats`)
- Inspect experiments (`--inspect [id]`)

---

## 7. Pending Tasks

### Current sprint: BAliBASE learned policy — branch `feat/balibase-learned-policy`
(Plan approved 2026-11-28; details in Update Log Nov 28. main + tag `baseline-pre-bali` frozen at `0d2a6a3`.)
- [x] P0.0 branch/tag + `.gitignore` (backups/, knowledge_learn/, logs_learn/)
- [x] P0.1 KB backup `backups/knowledge_20261128_0959/` (gzip verified)
- [x] P0.2 `src/benchmark/report.py` rewrite (timestamp, glossary, best result, mean/median, diversity + class splits, lengths, gap%)
- [x] P1 `src/benchmark/labels.py`, `features.py`, `split.py` → results/{labels,features,split}.jsonl (group split: BB/BBS never cross)
- [x] P2 `src/benchmark/sweep.py` cheap stage — DONE, 310/310 train+dev cases, 3720 rows, 0 err (8479s); ESM stage NOT run yet
- [x] P3 `src/benchmark/learn_policy.py` → `knowledge/bali_policy.json` + `benchmark/policies/bali3_20261129.json`
      (class table: ref11/12/30/50→muscle:align, ref20→mafft:--auto, ref40→--globalpair;
       thresholds dev SP 0.8785 vs mafft:--auto 0.8458; type tree acc 78.1%, action tree acc 70.4%)
- [x] P4 Store B: `sequence_type` per experiment, `type_stats.toon.gz`, type-aware warm start
- [x] P5 `run_pipeline(policy=auto|heuristic|bali|learned)` (auto default → bali iff policy exists),
      BALIBASE POLICY prompt block, `pipeline_case.py --policy`
- [x] P6 `src/benchmark/evaluate.py` on held-out test (76 cases, never swept):
      **SP 0.9026 vs 0.8956 mafft --auto (+0.007, W/T/L 40/8/28), TC 0.6365 vs 0.618 (+0.019),
      2.1 steps/case**; per class ref11 +0.044, ref50 +0.011, ref12 +0.001, ref20 +0.002,
      ref40 −0.004, ref30 −0.014 → `results/evaluate.json(l)`
- [x] P6b `src/benchmark/order_study.py` — where learned predictions may override thresholds
      (dev: thresholds 0.8785 > agree 0.8768 > class 0.8707 > learned/tree 0.8642 →
       `policy_action` default is `override="thresholds"`; trees still feed the LLM prompt + KB)

### Agent B (trimming) — separate package, separate env, separate store

| phase | work | state |
|---|---|---|
| 0 | repo inspection, Agent A discovery, tool verification | **done** (`agent_b/reports/phase0_plan.md`) |
| 1 | tree-folder validation (stop & ask if <10 independent families) | **done** — 60 usable Open_Orthobench families, 0 parse failures, 0 duplicates (`agent_b/reports/phase1_trees.md`) |
| 2 | `agent_b/` skeleton + the gating tests (column subset, import boundary, do-nothing, split leakage) | **done** (`agent_b/reports/phase2_report.md`, 16 passed / 1 skipped) |
| 3 | tree evaluator (IQ-TREE `LG+G -fast -alrt 1000`), split recovery, nRF, noise floor | **done** — machinery + real pilot (`agent_b/reports/phase3_metrics.md`, `phase3_dryrun_synthetic.md`) |
| 4 | trimmer wrappers (trimAl ×2, BMGE) + full label set | **done** (both verified, column-subset enforced) |
| 5 | ESM trimmer (learned importance, column deletion only) | **implemented + validated on real data** (`agent_b/reports/phase5_esm_trimmer.md`); its thresholds became *learned candidates* (9 grid variants) |
| 6 | train, thresholds learned from the tree outcomes, test once, end-to-end report | **done** — 60 families, 360 records, 13 candidates, nested CV + one-shot test + full statistics (`agent_b/reports/phase6_report.md`, `phase6_test_evaluation.md`) |
| 10 | **SABRE, test-only (2026-12-16)** — the decision engine on 40 SABRE cases, a dataset it never learned from (the knowledge base was isolated and asserted unchanged: 2 780 → 2 780) | **done** — **SP 0.7472 / TC 0.5605**, the best of the four arms (mafft 0.7356, muscle 0.7401, the learned policy 0.7465) and **+0.096 SP above the previous LLM loop** (0.6513, it trimmed and collapsed); it agreed with the policy on 39/40 cases and improved one; 0 fallbacks, 40/40 trees (`src/benchmark/eval_sabre.py`) |
| 9 | **the evidence-driven prompt + the workspaces (2026-12-08)** — the decision engine no longer receives a hardcoded rule script ("gap > 0.15 → switch tools"); it receives **what BAliBASE measured** (the aligner-quality table, the per-class table with the margins, the class tree as readable rules at 78 %, the action tree at 53 % stated as weak evidence) and decides. The repository gained a layer-based workspace set (`workspaces/NN_layer/` + `index.yaml`) that the prompt is generated from, so the prompt and the documentation cannot drift. Dropped the "keep the lowest-gap alignment" idea: measured on 310 BAliBASE cases that choice costs **0.152 SP** | **done** — the static prompt is 9 949 chars (~2 487 tokens, was 3 030); `src/ops/gen_workspace_rules.py` regenerates the evidence block from the fitted policy |
| 8 | **the full pipeline on 100 real Pfam families (2026-12-08)** — random Pfam families (≥40 sequences) deduplicated with `seqkit rmdup` and sampled to ≤50, run end-to-end (llama3 `--policy bali` → align → ESM-2 → Agent B → IQ-TREE) | **done** — 100/100 completed (alignment + tree + `decision.json` each); the learned policy does **not** transfer (gap 0.3679 vs the `mafft --auto` 0.3209, worse on 74/100); Agent B abstains on all 100 (`reports/pfam_testset_report.md`) |
| 7 | **the trimming question, closed (2026-12-08)** — tree-free proxy validation, the two-arm comparison (Agent A's alignment vs the true simulated MSA), a threshold that can actually fire (out-of-fold calibrated `tree_gain` objective), and the Mantel statistic's full signed range | **done** — verdict **NO-GO**: no tree-free signal beats "do not trim" (best −0.0013 on dev vs an oracle of +0.0354); trimming the *more faithful* alignment is worse (bmge −0.1245 vs −0.0662) and halves the headroom; the recalibrated rule trims 14 % of the test rows and still loses (−0.0073) → the conservative policy stays shipped (`agent_b/reports/proxy_validation.md`, `phase6_test_evaluation_tree_gain.md`) |

- **Final result (Agent B, 57 Open_Orthobench families, 360 records, 13 candidates)**:
  the thresholds are learned from the **tree outcomes**; the **tree-level composite
  decides** the labels and the log-likelihood is *reported* (the two metrics
  disagree in 71-123 cases per candidate: trimming moved the tree closer in exactly
  those cases where it deleted the best-fitting columns, -2079 nats in RefOG001
  alone). The composite is a **weighted sum** `w*nRF + (1-w)*(1-mantel)` with
  **w = 0.8** (topology first), hyper-tuned by `src/agent_b/training/tune_composite.py`:
  AUC vs the tree outcome **0.9316** (the old unweighted geometric mean: 0.7468),
  bounded <= 1 (max observed 0.963), and the lnL-verdict agreement stays flat at
  ~92 % for every w — a sanity check only, because the Mantel permutation test is
  invalid for trees. The rule trims on **2 %** of rows (nested CV, d_recovery
  -0.0153 [-0.0228,-0.0057]) and **5 %** on the held-out test (7 families, 504
  rows, scored once, all `esm_trim_g50_q40`; d_recovery -0.0087). Per candidate vs
  `none`: BMGE -0.0711 [-0.0944,-0.0491] (Holm p=3.8e-07), trimal_automated1
  -0.0454 (p=1.0e-06), trimal_gappyout -0.0123 (p=9.5e-04); MDD at 95 % power
  with 60 families 0.0096-0.033. Per-case oracle headroom **+0.0299** — real
  headroom, but not predictable from the observables (dev AUC 0.53).
- **Workflow**: `src/agent_b/cli/run_workflow.py --all` (staged, resumable:
  fetch -> assemble -> validate -> labels -> train -> labels-test -> evaluate ->
  report), with the test families labelled only after the model is frozen.
- **Env**: everything in the `seqTools` conda env (`envs/seqTools.yml`):
  iqtree 2.4.0, bmge 1.12 (+JRE), trimal, dendropy 5.1.3, scikit-learn 1.9.1,
  biopython, pytest, torch 2.15.0+cu132, transformers 5.7.0, requests
- **LLM**: Agent B's own client (`src/agent_b/runtime/llm_client.py`), model
  `qwen3.5:4b`, own 5-action JSON schema, `keep_alive: 0` so the 4 GB GPU stays
  free for ESM-2 between calls
- **RAG**: Agent B's own store `agent_b/rag_store/trim_observations.jsonl`,
  train families only, leave-one-family-out during training
- **Memory policy** (`src/agent_b/runtime/memory.py`): a finished agent's model is
  unloaded — Agent A's `llama3` stays stopped while Agent B works
- **Flag findings** (why we verify instead of guessing): IQ-TREE refuses `-B`
  together with `-fast` (so the fast search runs without UFBoot, supports from
  SH-aLRT); BMGE needs `-i/-t/-of` and rejects `--version`; DendroPy 5 uses
  `update_bipartitions()`; IQ-TREE needs equal-length sequences
- **Layer layout**: `src/{shared,agent_a,agent_b,benchmark,ops}` - the code by
  technical layer (see `workspaces/index.yaml` for the map and
  `workspaces/README.md` for the layer-to-code table). `src` is on `sys.path`.
- **Separation rules**: `src/agent_a/` = Agent A (frozen), `src/agent_b/` = Agent B; the
  import-boundary test forbids Agent B from importing Agent A's decision layer,
  reading `knowledge/bali_policy.json`, or touching Agent A's RAG files
  (`knowledge/*.toon.gz`, `tfidf_index.npz`, `experiments.jsonl.gz`). Agent B's own
  store: `agent_b/rag_store/trim_observations.jsonl` (train families only,
  leave-one-family-out queries).
- **Branch & tags**: Agent B lives on `feat/agent-b-trimmer` (to be merged into
  `feat/balibase-learned-policy` later); `agent-a-frozen` = the Agent A freeze
  point, `agent-b-scaffold` = the Agent B scaffold; backups
  `backups/knowledge_20261201_1302/` (Agent A's 160MB learning base, gzip -t +
  SHA256 manifest) and `backups/agentb_20261201_1302/` (Agent B's artefacts).
- **Trees**: `trainingTrees/<family>/{original_tree,generated_tree,generated_msa,
  generated_seqs}` (Newick). Data is local-only for now (not tracked in git);
  Phase 1 records a SHA256 per tree. `phase1_validate.py` stops and asks if there
  are fewer than ~10 independent families.
- **Metric set (Phase 3, tree-based)**: `nRF` (RF/(n-3)), `d_mantel` (1 - r over the
  trees' patristic distance matrices, branch lengths as inferred), `composite`
  **sqrt(nRF x d_mantel)** (0 = best, geometric mean as requested) + `composite_strict`
  (max; 0 only if both are 0 — the labels use it, because a geometric mean is 0 when
  either factor is 0), `ARI`, `split_recovery`, and **dlnl_site** (lnL of the
  generating topology under the alignment vs the `none` baseline, per site,
  `iqtree2 -te`) as the **primary** signal: the two trees come from different
  alignments, so tree-distance metrics alone conflate "fewer sites" with "worse
  tree". Labels (better/similar/worse) are baseline-relative and need **both**
  signals to agree; the band is the seed-to-seed noise floor; epsilon tuned on dev
  (default 0.002). **No Mantel p-value**: the permutation test is invalid for trees
  (Guillot & Rousset 2013; Lapointe & Legendre 1995) — significance comes from the
  noise floor + paired bootstrap CIs.
- **Decision = selection**: every candidate strategy is scored by its own model
  (P(better)); the best candidate wins above the dev-tuned threshold; `none` is
  always a candidate; without a trained model the answer is always `none`.
- **Pipeline proven end-to-end on a synthetic tree** (before any real tree
  arrives): simulate -> **Agent A aligns the simulated sequences**
  (`pipeline_case.py --policy learned`: deterministic, no LLM, still using Agent
  A's BAliBASE-learned policy) -> every candidate trimmed -> IQ-TREE per
  candidate -> scored against the generating tree -> labels -> Agent B's RAG
  store. Labels from that run: `none` similar, `trimal_gappyout` **worse**
  (removes ~88 % of the columns; the generating topology's likelihood drops by
  ~35 lnL/site), `trimal_automated1` worse, `bmge_default` similar,
  `esm_trim` similar. The dry-run records were deleted (the store is
  regenerated from the real trees). It also caught three real bugs (DendroPy 5
  `preorder_node_edges`/`Tree.newick`, Agent A missing from the loop, a flat
  split flag instead of family-level splits) — all fixed in `9b61df1`.
- **Key finding (Phase 5, real data)**: on BAliBASE, 80-98 % of the gap-rich
  columns of an alignment ARE the core columns of the reference — so *every*
  gap-based trimmer (trimAl, BMGE, ours) preferentially deletes the family's
  core blocks. That is the mechanism behind Agent A's negative trim deltas
  (SP −0.008…−0.036 per band) and it predicts trimming will not help tree
  accuracy on this data. A trimmer can only win by learning *which* gap-rich
  columns are safe to drop (Phase 6)

**Agent A (alignment design) is frozen** — the aligner-chooser contract is final
(probe → select tool+parameters → run → accept; no refine/trim/ESM in this agent).
The trimming decision moves to **Agent B**, whose brief is `agent_b/SPEC.md`: it owns
`knowledge/sim_trim_policy.json`, its own RAG store, and the tree-based evaluator
(IQ-TREE/AliSim). The measured trim signal Agent B can start from is exported by
this policy under `trim.candidates` (per base × strategy SP deltas) and `esm`
(band tables); Agent B may re-derive its own from the sweep.

Sprint leftovers:
- [x] **Agent contract refactor (aligner-chooser)**: the learned agent now selects
      the best tool + parameters once and produces one alignment
      (probe -> select -> run -> accept, max 2 alignments, 1.92 steps/case on the
      test split). No refine, no trim, no ESM in this agent; trim + ESM data are
      exported for the future trim/ESM agent (`trim.candidates`, `esm` bands).
      The hidden auto-switch escalation and the accept->refine override are now
      heuristic-mode only, so the learned policy is authoritative.
- [x] **Parameter variants are first-class actions** (11 in total, measured on all
      310 train+dev cases): the four MAFFT algorithms with affine penalties
      (`--op 2 --ep 0.123`) and `muscle:super5`. They win 30% of cases as the
      per-case best action and lift the oracle by +0.0030.
- [x] **Mode comparison redone out-of-sample** (5-fold CV, each mode fitted on the
      fit folds): always_muscle 0.8846, thresholds 0.8845, class 0.8840,
      tree 0.8802 -> the default stays `thresholds`; the earlier dev-based
      comparison was biased (thresholds were fitted on dev).
- [x] **Band table measured and dropped**: with the full 11-action vocabulary no
      observable-based selector beats always-MUSCLE on dev (0.8596 vs 0.8594,
      oracle 0.8739) -> the remaining +0.0104 SP of test headroom is not
      reachable from the observables we have.
- [x] Oracle ceiling run: **policy SP 0.9040** vs mafft--auto 0.8956
      (**oracle 0.9141**, regret **0.0102**), W/T/L 40/8/28, TC 0.6452 vs 0.618,
      2.08 steps/case, 19.4 s/case on the 76 held-out test cases.
      Per class: ref11 +0.0435, ref50 +0.0110, ref20 +0.0073, ref12 +0.0001,
      ref40 -0.0037, ref30 -0.0104; final tool `muscle:align` on 70/76 cases.
- [x] Threshold fit split measured both ways: dev-only (77 cases) -> test
      SP 0.9040 / regret 0.0102; train+dev refit (310 cases, flag
      `--thresholds-split train+dev`) -> test SP 0.9032 / regret 0.0109.
      The dev-fit ships (the refit overfits slightly); the flag stays for
      future data.
- [x] Hill-number thresholds learned from BAliBASE: `hill_metric`/`hill_cut`/
      `hill_tool` are part of the coordinate search and mirrored in runtime
      policy_action (+ strategy-level switching: state now tracks current
      strategy in pipeline/evaluate/order_study) — commit 2eb2aae.
      Result: honestly `hill_cut=None` — on this sweep the identity/gap rules
      already cover every decision (hill_q1 range 1.04-6.08, cuts 4+ fire on
      14/77 dev cases at most, and muscle wins in every Hill segment), so no
      Hill cutoff adds SP. Trees still consume m_hill_q1_avg features.
- [x] esm_post rewritten: old refine_gaps DISCARDED the input alignment
      (de-novo NW, mean delta -0.785 SP, 0/101 wins). New version does greedy
      gap-run relocation on the base alignment guided by ESM column cohesion —
      headers + residue content preserved, delta spread -0.039..+0.054.
      Re-measured on 162 cases / 324 rows: no band with n>=3 and positive mean
      delta -> learned *avoid* (post_band=None) and the runtime now uses the
      learned band instead of the hardcoded gap>0.12 rule.
- [x] ESM probing learned-avoid too: esm2 loses in every gap band
      (-0.06..-0.49 mean delta) -> esm_gap=None, probe_band=None.
- [x] Speed: persistent ESM batch worker (`src/benchmark/esm_batch.py`: one model
      load per shard instead of per row, esm2 alignment reused for its trim),
      length-sorted padded embedding batches, adaptive device (GPU only if it
      fits — a local ollama usually holds the GPU, so ESM falls back to CPU),
      incremental column metrics in refine_gaps (BB20008 410s -> 76s).
      Learning itself is 0.7 s.
- [x] sp_tc trim scoring fixed (residue indices anchored to reference;
      trimal deletes residues, old scoring gave SP=0 on 22 cases)
- [x] Benchmark report regenerated (`report.txt`): the learned-policy pipeline
      reaches the best fixed aligner (SP 0.728 / TC 0.529, same as muscle) vs
      the previous pipeline's SP 0.145 / TC 0.034, at 23 s vs 133 s per case.
      The bench now sees the shipped policy (MSA_BALI_POLICY) — without it the
      bench measured the heuristic fallback.
- [ ] ref30 test regression (-0.010 on test, +0.044 on dev): investigate
      without tuning on test (use dev only)
- [ ] **Richer observables** for the chooser: per-column gap distribution,
      k-mer profile, secondary-structure/fold signals — the current observables
      cannot separate the cases where muscle loses to mafft/parameter variants
      (see the band-table measurement above)
- [ ] The trim/ESM agent: it should learn from the exported
      `trim.candidates` + `esm` band tables rather than re-running the sweep
- [x] `mafft --retree 1` rows equalled `--auto` — FIXED: `src/agent_a/align/msa_runner.py`
      now splits value-carrying strategies into two argv items instead of
      silently falling back to `--auto` (the 310 stale rows were purged and
      re-measured: SP 0.8070 vs --auto 0.8643, --globalpair 0.8547,
      --localpair 0.8431, --genafpair 0.8287). The fake duplicate had also
      made ref20's class-table margin read +0.000; it is now +0.007.
      `--retree 1` was added to the coordinate-search grid.

### High Priority
- [ ] Run batch builder on all 30,007 Pfam families
- [ ] Test warm start effectiveness as KB grows
- [ ] Test pipeline on novel protein families
- [ ] Give Agent B trees for the real families (the trimming rule can only be
      learned from tree supervision — a new MSA alone is not labelable)

### Medium Priority
- [ ] Add web dashboard (Flask/Streamlit)
- [ ] Add phylogenetic tree integration
- [ ] Add parallel iteration (try multiple strategies simultaneously)
- [ ] Improve ESM-2 alignment quality (affine gap penalties, larger models)

### Done
- [x] Migrate storage to TOON + sparse NumPy
- [x] Dashboard commands for storage inspection
- [x] Warm start from similar experiments
- [x] User-defined warm start threshold
- [x] IDF document frequency fix (sparse search works)
- [x] Strategy key quote stripping
- [x] Ollama timeout fix
- [x] Experiment inspect command
- [x] Hill numbers for column diversity scoring
- [x] ESM-2 embedding-based alignment (650M model)
- [x] 3-tool auto-switch (mafft ↔ muscle ↔ esm2)
- [x] Hill numbers in LLM prompt + column report
- [x] Safe batch builder with signal handling
- [x] Timeout enforcement for stuck pipelines
- [x] Min sequences filter for small families
- [x] Pfam data processing (30,007 families)
- [x] Resume support for batch building (gzip sidecar)
- [x] Gzip knowledge storage via gzip subprocess (append + read)
- [x] ESM probability/conservation post-analysis (`--esm-analysis`)
- [x] Rule-based decision layer + metrics echo validation
- [x] Per-tool extra_args sanitization (fixes MUSCLE invalid-command crash)
- [x] Trimal strategy rotation (gentle-only: `-gappyout` ↔ `-automated1`, indels kept)
- [x] MUSCLE -maxiters ≥1000 + MAFFT --maxiterate ≥1000 clamps
- [x] KB cleanup (4.3GB backups removed, stale gz shadowing fixed)
- [x] TOON decoder quote-accumulation bug fixed

### Low Priority
- [ ] Docker containerization
- [ ] Cloud deployment
- [ ] Multi-user support
- [ ] Authentication
- [ ] API endpoint (FastAPI)

---

## 8. Bugs / Issues / Failed Attempts

### Resolved
1. **MAFFT not in PATH** → Fixed by using `conda run -n seqTools mafft` instead of `which mafft`
2. **Trimal version flag wrong** → Changed from `-version` to `--version`
3. **Indentation error in trimal_runner** → User fixed manually
4. **Extra args carrying trimal options to MAFFT** → Added `just_trimmed` flag to skip extra_args update
5. **Log showing empty extra_args** → Reordered logging to happen AFTER params update
6. **Path issues in dashboard** → Fixed with `pathlib.Path(__file__).parent.resolve()`
7. **Sequence signature type mismatch** (set vs list) → Converted list to set on retrieval
8. **MUSCLE v5 argument order** → Moved `-perm`/`-perturb`/`-replicates` AFTER input file
9. **diversified doesn't allow -perm** → Expected behavior (use perm with regular align)
10. **compute_metrics not defined** → Changed to `compute_extended_metrics`
11. **IDF formula bug** → Used term count instead of document frequency; sparse search returned no results
12. **Strategy key quote accumulation** → Keys gained `\"` on every round-trip
13. **Ollama timeout** → Default 30s too short for large prompts; set to 120s
14. **TOON decoder escape handling** → `\"` un-synced quote tracking in `_find_top_colon`
15. **Zombie processes on Ctrl+Z** → Fixed with signal handling and SIGTSTP ignore
16. **Child processes not cleaned up** → Fixed with process group management
17. **MUSCLE "Invalid command line" crash (PF19758)** → LLM echoed MAFFT default flags (`--maxiterate 0 --op 1.53 --ep 0.0 --nuc`) into `extra_args` for a muscle run; fixed with per-tool `_sanitize_extra_args` in `ai_controller.py`, extra_args clearing on `change_tool`, and a muscle_runner whitelist
18. **Stale `experiments.jsonl.gz` shadowed live JSONL** → `load_knowledge` preferred a stale .gz (37 records) over the live file (39); fixed by making gzip the single canonical store
19. **Trimal always used `-strict`** → strategy hardcoded in rule engine, converged override, and LLM prompt; fixed with `_pick_trim_strategy()` severity + rotation
20. **MUSCLE strategy/algorithm key mismatch** → pipeline stored mode in `params["strategy"]` but runner read `params["algorithm"]` (super5/progressive silently ignored); runner now reads both
21. **`--maxiters` before input file crashes muscle 5.3** → must be placed after the input file; `-progressive` rejects it entirely (skipped for that algorithm)
22. **Batch builder resume never skipped anything** → compared experiment UUIDs against family filenames; fixed with gzip sidecar `processed_families.txt.gz`
23. **TOON decoder quote accumulation** → numeric string keys re-quoted exponentially on round-trip (`_decode_key()` added)
24. **TRIMAL_STRATEGIES contained flags that don't exist in trimAl v1.5** → `-gapped`, `-nogap`, `-soft`, `-verystrict` are invalid (only `-strict` worked — the real reason trimal "never changed strategy"); replaced with validated flags: `-gappyout`, `-strict`, `-strictplus`, `-automated1`, `-nogaps`

### Known Issues
1. **LLM doesn't always follow rules** (e.g., says "gap < 0.1" when it's 0.22) - mitigated with safety override + metrics echo validation
2. **AI rarely switches to MUSCLE** - prompt should encourage it more
3. **Duplicate detection uses k-mer Jaccard for `_is_duplicate` but TF-IDF for `find_similar_experiments`** - inconsistent
4. **MUSCLE 5.3 accepts `-maxiters` but reports "Option -maxiters not used"** - muscle 5 has no iteration cap; flag is passed for compatibility (min 1000), real quality knobs are `-replicates`/`-perm`
5. **`-progressive` algorithm rejects `-maxiters`** - flag skipped for that algorithm only

### Failed Attempts
1. **MUSCLE v3 syntax** - Tried using `muscle -in` (v3 syntax) but user has v5 which uses different CLI
2. **stratified with -perm** - MUSCLE refuses this combination
3. **UniRef approach** - Abandoned in favor of Pfam for knowledge base building

---

## 9. Key Decisions and Reasoning

| Decision | Reasoning |
|----------|-----------|
| **TOON + sparse storage** | LLM-readable text + fast cosine search via numpy/scipy |
| **Two conda envs** | `AI` for numpy/scipy/torch, `seqTools` for alignment tools - avoids conflicts |
| **TF-IDF over Word2Vec** | No external dependencies, better than k-mer Jaccard |
| **Ollama local LLM** | User has it installed, no API costs |
| **Conda env `seqTools`** | User specified it explicitly |
| **Safety override on accept** | LLM often hallucinates good metrics; force retry if bad |
| **Auto-trim on converged-but-bad** | If alignment is stable but poor, trim rather than retry MAFFT |
| **Warm start from similar experiments** | Avoids repeating failed strategies; LLM gets full action history |
| **User-defined warm start threshold** | Flexibility to be aggressive (0.6) or conservative (0.9) |
| **MUSCLE v5 syntax** | Updated to support diversified/stratified/maxcc ensemble features |
| **Hill numbers for column scoring** | Multi-scale diversity: q0=richness, q1=true diversity, q2=inverse Simpson |
| **ESM-2 for protein alignment** | Captures deep evolutionary signal beyond k-mer matching |
| **ESM-2 650M over ProtT5** | Lighter (1.5GB vs 6GB), still effective for alignment |
| **Star alignment for ESM-2** | Center-star strategy for multiple sequences with embedding scoring |
| **3-tool auto-switch** | mafft ↔ muscle ↔ esm2 cycle for maximum coverage |
| **Pfam over UniRef** | 30,007 well-curated families vs single large dataset |
| **Safe batch builder** | Signal handling, timeout enforcement, child cleanup for long runs |

---

## 10. Coding Conventions

- **Type hints** on all function signatures
- **No comments** unless explicitly asked
- **Pure stdlib** (no pip install required)
- **Path safety**: Use `pathlib.Path(__file__).parent.resolve()` for absolute paths
- **Error handling**: Raise `RuntimeError` with clear message on tool failure
- **Subprocess**: Use `conda run -n seqTools <tool>` pattern
- **Logging**: Use existing `logger.log_step()` then `logger.save(exp_id)`
- **JSON storage**: One record per line, easy to append

---

## 11. Dependencies

### System Requirements
- Linux
- Conda (miniforge3)
- Python 3.12
- Two conda envs:
  - `AI` env: numpy, scipy, torch, transformers (for RAG/ML)
  - `seqTools` env: mafft, muscle v5, trimal (for alignment tools)

### Python
- `numpy` + `scipy` (sparse matrices, TF-IDF index)
- `torch` + `transformers` (ESM-2 protein embeddings)
- `requests` (Ollama HTTP calls)
- Standard library: `subprocess`, `tempfile`, `shutil`, `os`, `json`, `uuid`, `pathlib`, `datetime`, `math`, `re`, `collections`, `multiprocessing`, `signal`
- `ollama` server running locally (default: `http://localhost:11434`)

---

## 12. Environment Setup

```bash
# 1. Create conda env (if not exists)
conda create -n seqTools python=3.12

# 2. Install tools
conda install -n seqTools -c bioconda mafft
conda install -n seqTools -c bioconda muscle
conda install -n seqTools -c bioconda trimal

# 3. Install Ollama (system-level)
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
ollama pull llama3

# 4. Verify
conda run -n seqTools mafft --version
conda run -n seqTools muscle --version
conda run -n seqTools trimal --version
```

---

## 13. Commands Reference

### Run Pipeline
```bash
cd /home/user/AI
python run_pipeline.py <fasta_file> -n <iterations> -t <tolerance> -p <patience> -w <warm_start_threshold>
# Example:
python run_pipeline.py test.fasta -n 10
python run_pipeline.py test.fasta -n 5 -w 0.9   # conservative warm start
python run_pipeline.py test.fasta -w 0.6          # aggressive warm start
python run_pipeline.py test.fasta --esm-analysis  # + ESM conservation analysis
python run_pipeline.py test.fasta --esm-analysis --esm-refine-gaps --esm-alpha 2.0
```

### Build Knowledge Base
```bash
cd /home/user/AI

# Preview families
python src/agent_a/build/build_knowledge.py --dry-run --limit 100

# Run with safety features
python src/agent_a/build/build_knowledge.py --limit 100 --timeout 300 --min-seqs 10

# Resume after interrupt
python src/agent_a/build/build_knowledge.py --resume --limit 100

# Run all families (background) — preferred launcher
./build.sh                 # fresh wipe + full batch
./build.sh --resume        # continue existing KB
# PID: logs/batch_knowledge.pid (also build.pid) · log: logs/batch_knowledge.log
```

### Dashboard
```bash
cd /home/user/AI/scripts
python dashboard.py --dashboard
python dashboard.py --strategies
python dashboard.py --timeline
python dashboard.py --validate
python dashboard.py --report
python dashboard.py --export my_export.zip
python dashboard.py --import my_export.zip
python dashboard.py --clean 10
python dashboard.py --feedback <exp_id>
```

### Tests
```bash
cd /home/user/AI/scripts
python test_pipeline.py
```

### Direct Tool Use
```python
from msa_runner import run_msa
from muscle_runner import run_muscle
from trimal_runner import run_trimal
from extended_metrics import compute_extended_metrics
from ai_controller import decide_action
```

---

## 14. Important Configs

### `run_pipeline.py` defaults
- `max_iterations = 10`
- `convergence_tolerance = 0.01`
- `convergence_patience = 2`
- `warm_start_threshold = 0.8`
- `esm_analysis = False` (`--esm-analysis` enables post-alignment ESM conservation analysis)
- `esm_refine_gaps = False` (`--esm-refine-gaps` enables ESM-informed gap refinement)
- `esm_alpha = 2.0` (`--esm-alpha` scales position-specific gap penalties)

### Pipeline behavior
- Default tool: `mafft`
- Default strategy: `--auto`
- Auto-trim threshold: `gap_fraction > 0.15`
- Accept threshold: `gap_fraction < 0.1 AND instability < 0.01`
- Trimal strategy picker: always gentle — start `-gappyout`, rotate to `-automated1` on repeated trims; `-strict`/`-strictplus`/`-nogaps` rejected (indels must survive)
- MUSCLE: `-maxiters` always passed (min 1000, after input file); MAFFT `--maxiterate` clamped to min 1000

### AI Controller
- `allowed_actions`: accept, refine, trim, change_tool, change_strategy, stop
- `allowed_tools`: mafft, muscle, esm2
- `allowed_modes`: auto, localpair, globalpair, fast, align, progressive, super5, local, global
- Retries LLM once on bad JSON

### RAG
- Duplicate threshold: 70% sequence similarity
- TF-IDF k-mer size: 6
- Warm start threshold: 80% cosine similarity (configurable via `-w`)
- Retrieval: top 3 experiments
- Sparse cosine search via scipy CSR matrix

### Batch Builder
- Timeout per family: 300s (configurable via `--timeout`)
- Min sequences: 10 (configurable via `--min-seqs`)
- Max sequences per family: 8000 (configurable via `--max-seqs`)
- Log file: `logs/batch_knowledge.log`

---

## 15. APIs / Models / Tools Used

| Tool | Version | API |
|------|---------|-----|
| MAFFT | 7.526 | CLI via `conda run` |
| MUSCLE | 5.3 | CLI via `conda run` |
| trimal | 1.5.rev1 | CLI via `conda run` |
| Ollama | latest | HTTP POST `http://localhost:11434/api/generate` |
| llama3 | latest | via Ollama |
| ESM-2 | 650M | Local model (HuggingFace transformers) |

---

## 16. Current Blockers

**Ollama stability under batch load** — llama3 wedges when the batch sends large RAG prompts (generate hangs, all subsequent requests time out). Mitigations in place: `num_predict=200` cap, LLM-failure fallback in pipeline, restart via `sudo systemctl restart ollama`. Watch `logs/batch_knowledge.log` for consecutive `Read timed out` — if seen, restart Ollama and `--resume` the batch.

Other observations:
- AI tends to use `mafft` for everything; doesn't switch to MUSCLE (rule layer helps)
- AI hallucinates about metrics - mitigated by safety override + metrics echo check
- Knowledge base building takes ~2-3 minutes per family (LLM-bound when it works)

---

## 17. Next Recommended Steps

0. **Continue the learned-policy sprint** on branch `feat/balibase-learned-policy` (state + checklist in §7 and Update Log Nov 28): next is **P1 `src/benchmark/labels.py`** (parse `qscore/` oracle + class from case id). `main` stays frozen at `0d2a6a3` / tag `baseline-pre-bali`.
1. **Run fresh batch build** — `./build.sh` (wipes knowledge/+logs/, starts full 30k Pfam run, PID in `logs/batch_knowledge.pid` + `build.pid`); or `./build.sh --resume` after interrupt
2. **Monitor batch health** — `tail -f logs/batch_knowledge.log`; consecutive `Read timed out` = Ollama wedged → `sudo systemctl restart ollama` → `./build.sh --resume`
3. **If Ollama keeps wedging**: reduce prompt size (cap `rag_context` in `ai_controller._build_prompt`), or switch batch to a smaller model, or add Ollama keep-alive/queue tuning
4. **Test warm start effectiveness** — Verify that similar experiments are found and used once KB has volume
5. **Test on novel proteins** — Run pipeline on unseen protein families
6. **Muscle strategy diversity** — muscle always ran `align`; consider enabling `super5`/`progressive` for large/diverse families
7. **Watch indels** — if finals still hit gap=0 with no trim, inspect ESM star-aligner (gentle trims alone may not be the only path)
8. **Add web UI** — Streamlit or Flask for browser-based interaction
9. **Multi-objective optimization** — Currently only optimizes gap_fraction
10. **Improve ESM-2 alignment** — Affine gap penalties, larger models (ESM-2 15B)

### Future direction (see also FutureUpdates.md)
- **Phase 2**: pLM perplexity-based difficulty prediction → pre-select tools before running
- **Phase 3**: ProtT5/embedding-based alignment scoring as extra metric
- **Phase 4**: Hybrid tool selection from embedding distances
- **Knowledge quality**: use accumulated `strategy_stats` to bias RAG recommendations; retire strategies with high failure rates
- **Batch throughput**: parallelize families (careful with Ollama queue — `OLLAMA_NUM_PARALLEL=1` currently)

---

## 18. Continuation Plan (for new session)

### Step 0: Branch + safety-net state (learned-policy sprint)
```bash
cd /home/user/AI
git branch --show-current      # expect: feat/balibase-learned-policy (all new work)
git status                     # expect: clean at start of session
git log --oneline -3           # baseline: baseline-pre-bali @ 0d2a6a3 (main frozen, do NOT touch)
ls backups/knowledge_20261128_0959/   # KB backup (restore: cp -a .../* knowledge/)
# isolate KB/logs when running learning loops:
export MSA_KNOWLEDGE_DIR=knowledge_learn MSA_LOGS_DIR=logs_learn
```

### Step 1: Verify environment
```bash
conda run -n seqTools mafft --version
conda run -n seqTools muscle --version
conda run -n seqTools trimal --version
ollama list
ls /home/user/AI/scripts/
ls /home/user/AI/knowledge/
ls /home/user/AI/data/pfam/families/ | wc -l  # Should be 30007
```

### Step 2: Run smoke test
```bash
cd /home/user/AI
python run_pipeline.py test.fasta -n 2
python src/agent_a/build/build_knowledge.py --dry-run --limit 10
```

### Step 3: If something is broken
- **MAFFT error**: Check conda env, reinstall with `conda install -n seqTools -c bioconda mafft`
- **MUSCLE error**: Check v5 syntax in `muscle_runner.py` (MUSCLE v3 uses different flags)
- **LLM error**: `ollama serve` then `ollama pull llama3`
- **Import error**: Check `sys.path.insert` in `run_pipeline.py` adds `src/`
- **Batch builder hangs**: Check `logs/batch_knowledge.log` for TIMEOUT entries

### Step 4: Continue development
- Read this handoff doc first
- Check pending tasks in section 7
- The code is in `/home/user/AI/scripts/`
- The knowledge base is in `/home/user/AI/knowledge/`
- Logs are in `/home/user/AI/logs/`
- Pfam families are in `/home/user/AI/data/pfam/families/`

### Key file to start with
- `pipeline_loop.py` - Main orchestrator
- `ai_controller.py` - LLM decision logic
- `extended_metrics.py` - 5 new metrics
- `embeddings.py` - TF-IDF + fingerprint
- `muscle_runner.py` - MUSCLE v5 with ensemble support
- `build_knowledge.py` - Safe batch builder

### Important: Always test after changes
```bash
cd /home/user/AI
python run_pipeline.py test.fasta -n 2
```

---

## 19. Session Statistics

- **Duration:** ~10 weeks (June 2 - September 5, 2026), extended to October 30, 2026
- **Files created:** 40+ Python files
- **Lines of code:** ~5000+ LOC
- **Iterations tested:** 60+ pipeline runs
- **Knowledge base:** reset clean (gzip store via subprocess, backups removed)
- **Tools integrated:** 4 (MAFFT, MUSCLE, trimal, ESM-2)
- **Metrics:** 14 (3 basic + 5 extended + 6 Hill numbers)
- **RAG features:** 8 (storage, retrieval, TF-IDF, sparse search, warm start, duplicate detection, weighted recs, cross-validation)
- **Dashboard commands:** 14
- **Test suite:** ~30 tests passing
- **Pfam families:** 30,007 (ready for batch processing)
- **Batch builder:** Safe with signal handling, timeout enforcement, gzip resume sidecar
- **Documentation:** README.md, HANDOFF.md, FutureUpdates.md, FlowChart.md (Mermaid system map), ALIGNMENT_SCORING.md (scoring reference), ContactPairMapping.md (contact-pair ideas)

---

## 20. Contact / Context for Continuation

**User:** Inder (AI bioinformatics researcher)
**Goal:** Build AI that runs MSA and evaluates if good/bad
**Key insight:** System learns over time which strategies work for which problems
**Demo audience:** Someone who needs to see the AI learn and improve alignment

When continuing, ask user:
1. What's the most important next feature?
2. Are there specific test cases to validate against?
3. Any new tools to integrate (ClustalW, ProbCons, etc.)?
4. What evaluation criteria matter most (speed, accuracy, both)?

---

## Update Log

### June 2, 2026: Storage migrated to TOON + Sparse NumPy
- New files: `toon_format.py`, `tfidf_sparse.py`
- Modified: `rag_store.py`, `rag_retrieve.py`, `rag_advanced.py`
- TOON decoder bugs fixed (4 issues)

### June 2, 2026 (later): TOON/sparse storage validated end-to-end
- Pipeline run time: ~2.5 minutes for test_variable.fasta
- Fixes applied: path resolution, escape handling, tabular array detection

### June 2, 2026 (final): Dashboard + Demo + Tests Complete
- New file: `format_tools.py` (5 commands)
- Wired into `dashboard.py`
- 5 new tests added (10/10 passing)

### June 9, 2026: Warm Start Feature
- New function: `find_warm_start()` in `rag_retrieve.py`
- CLI arg: `-w` for warm start threshold
- New test: `test_warm_start()` (12/12 passing)

### June 10, 2026: Hill Numbers + ESM-2 Alignment
- New metrics: Hill numbers (q0, q1, q2)
- New modules: `protein_embeddings.py`, `esm_aligner.py`
- Pipeline integration: ESM-2 as third tool
- New tests: `test_hill_numbers()`, `test_esm_alignment()` (15/15 passing)

### September 5, 2026: Safe Batch Builder + Pfam Data
- New module: `build_knowledge.py` (safe, signal handling, timeout enforcement)
- Pfam data processed: 30,007 family .faa files
- Features: resume support, min sequences filter, dry-run mode
- Safety: signal handlers, child process cleanup, timeout enforcement
- Documentation: README.md, HANDOFF.md, FutureUpdates.md updated

### September 5, 2026: Path-Independent Scripts + Portable Drive
- Created `src/agent_a/core/config.py` with shared constants (CONDA_ENV, PROJECT_ROOT, paths)
- Updated all runners to import from config (removed duplicate CONDA_ENV)
- Fixed hardcoded paths in `pfamSep.py` and `build_knowledge.py`
- Created `envs/seqTools.yml` and `envs/ai.yml` for conda environment setup
- Created `setup.sh` (Linux/Mac) and `setup.bat` (Windows) setup scripts
- All scripts now work from any directory (tested from /tmp)
- Portable drive setup: code, families, models go on drive; knowledge base stays local

### October 29, 2026: Gzip Storage + ESM Probability Analysis
- Knowledge base migrated to gzip: `experiments.jsonl.gz` (append-only, one gzip member per record), `strategy_stats.toon.gz`
- All reads/writes via shell `gzip -c`/`gzip -dc` subprocess pipes in Python (`rag_store.py`, `rag_retrieve.py`)
- Removed `knowledge/backup/` (~4.3GB) and wiped stale knowledge files
- Fixed stale-gz priority bug (stale .gz shadowed live JSONL)
- New `esm_analysis.py`: ESM-2 MLM head residue probabilities, conservation vs Hill q1 correlation, misaligned column report, position-specific gap refinement
- New CLI flags: `--esm-analysis`, `--esm-refine-gaps`, `--esm-alpha`
- TOON decoder `_decode_key()` fix (quote accumulation)
- Rule-based decision layer + metrics echo validation + TF-IDF duplicate detection
- 4 new ESM tests (22 total)

### October 30, 2026: MUSCLE/TRIMAL Hardening + Docs
- Root-caused PF19758 crash: LLM sent MAFFT defaults as muscle extra_args → added `_sanitize_extra_args` per-tool whitelist in `ai_controller.py` + runner-level filter
- `change_tool` now clears `extra_args` (no cross-tool leakage)
- MUSCLE `-maxiters` min 1000 (after input file; skipped for `-progressive` which rejects it); MAFFT `--maxiterate` min 1000 clamp
- Fixed `strategy` vs `algorithm` key mismatch (muscle modes super5/progressive now reachable)
- Trimal strategy rotation via `_pick_trim_strategy()` (severity + rotation; removed 3 hardcoded `-strict` sites)
- Batch builder resume rewritten: gzip sidecar `processed_families.txt.gz` (old UUID-vs-filename comparison never matched)
- `build_knowledge.py`, `README.md`, `HANDOFF.md` updated; knowledge base wiped clean

### November 4, 2026: Trimal Flag Validation + LLM Safeguards + Batch Diagnosis
- **Trimal flags validated against installed trimAl v1.5.rev1**: old set (`-gapped`, `-nogap`, `-soft`, `-verystrict`) mostly invalid — only `-strict` worked (root cause of "trimal never changes strategy"). Replaced with `-gappyout`, `-strict`, `-strictplus`, `-automated1`, `-nogaps` across `trimal_runner.py`, `pipeline_loop.py`, `ai_controller.py`, `knowledge_base.py`, tests, docs. Bug #24 in HANDOFF.
- **Batch knowledge build launched** (PID file: `logs/batch_knowledge.log`, `logs/batch_knowledge.pid`); ~96 families processed before Ollama issues
- **Ollama llama3 repeatedly wedged** during batch: every `/api/generate` hung (read timeout 120s, server `500 | 2m0s`); families that fired rule-based accept without LLM still succeeded (`1 iters`). Fix: `sudo systemctl restart ollama`. Pattern: worked after restart, wedged once batch sent large RAG prompts
- **LLM safeguards added**:
  - `llm_core.py`: `options: {"num_predict": 200}` caps generation length (prevents runaway generations wedging the runner)
  - `pipeline_loop.py`: `decide_action` wrapped in try/except — on LLM failure falls back to safe decision (accept if gap<0.15, else severity-based trim) instead of failing the family
- **Verified**: 22/22 tests pass; strategy rotation confirmed in `knowledge/strategy_stats.toon.gz` (trim used `-gappyout`/`-strict`/`-strictplus`/`-nogaps`); tool usage from logs: mafft 487 iters (mostly `--auto`, 8 strategy switches), muscle 56 (always `align`), esm2 66 (`local`)
- **Batch status at session end**: not running; resume sidecar has 96 families; failed families not marked → `--resume` retries them

### November 6, 2026: Dashboard Split + Gap Stats + ESM Gap Probing + Post-Correction Learning
- **Stats split by problem type** (hard first, good_quality = reference): dashboard outcomes/Δgap block, tool usage, strategy performance, learning curve; `--validate` shows 2 samples per problem type
- **Mean/median gap reporting** replaced raw `avg Δgap`: `gap init/final mean+med` + `reduction mean/med %` (`(init−final)/init×100`, init=0 skipped); helper `_gap_set_stats` in `visualization.py`
- **Learning curve rewritten**: cumulative-by-n checkpoints (~4 quartiles per problem type) + Growth line first→last — no more date buckets
- **ESM gap-band learning (this change)**:
  - `actions_tried[].tool` stored (`rag_store.py` + `_tool_used` stamped in `pipeline_loop`)
  - Probe rule: gap ∈ [0.12, 0.40], esm2 not yet tried → `change_tool esm2` once (unlimited seqs); also fires when learned threshold exists and gap > thr
  - `esm_gap_stats.toon.gz`: per 0.05 band {n, success, sum_delta}; success = Δgap≥0.02 or after<0.15
  - `get_esm_threshold()`: lowest band n≥3 & ≥50% success else default 0.25; `get_esm_gap_hint()` injected into LLM rag_context
  - Dashboard: `ESM-2 BY GAP BAND` section (`--tools` / `--dashboard`)
- **ESM post-correction learning + warm-start seeding (this change)**:
  - `esm_post` mode: `always` (build_knowledge) | `if_bad` (CLI default, gap>0.12 and advice≠avoid) | `off`
  - After main loop: optional `run_esm_analysis(refine_gaps=True)`; store `esm_post_applied`, `esm_gap_before/after` on record
  - `esm_post_stats.toon.gz` + `get_esm_post_advice` (use/avoid/explore) + `get_esm_post_hint` in LLM context; dashboard `ESM POST-CORRECTION BY GAP BAND`
  - `derive_warm_plan`: start = lowest-gap successful align (may be esm2 = direct esm), plan = later success steps, avoid = failed; seeds `current_params` + failed trim flags into `trim_tried`; context lines include `tool=`
- **Tests**: 30/30 (new `test_esm_post_stats`, `test_esm_post_decision_gate`, `test_derive_warm_plan`)
- **Batch**: `esm_post` switched `always`→`if_bad` (selective post-correction; ~7% of finals would fire); relaunch with `--resume`

### November 11, 2026: Indel-Safe Trims + ESM Threshold Hygiene + Fresh Build
- **Gentle-only trimal** (indels must survive): `TRIM_STRATEGY_ORDER = ["-gappyout", "-automated1"]`; severity logic always starts `-gappyout`; rule paths + LLM fallback use `-gappyout`; `ai_controller` prompt/sanitize and `trimal_runner` reject `-strict`/`-strictplus`/`-nogaps` (they wipe gap columns — 26 KB records went init>0.05 → final 0)
- **ESM threshold no longer 0**: `get_esm_threshold()` ignores bands with `lo < 0.10` (the 0.00–0.05 band was 100% “success” via `after<0.15` and forced thr=0, so every gap fired ESM). Live thr now 0.10 (from `0.10–0.15`, n=18, 78%)
- **Resume sidecar hardened**: `get_processed_families` runs `gzip -dc` with `check=False` (rc 0|2) so multi-member trailing garbage no longer crashes `--resume` (78 families readable)
- **Tests updated**: gentle trim expectations, sanitize rejects aggressive flags, low-gap band ignored for threshold → **~30/30 pass**
- **`build.sh` launcher**: default wipes `knowledge/` + `logs/` then starts full batch with AI-env python; `--resume` keeps KB; PID → `logs/batch_knowledge.pid` + `build.pid`; log → `logs/batch_knowledge.log`
- **Docs**: README / HANDOFF / FutureUpdates updated for gentle trims, thr filter, `./build.sh`
- **KB wiped then rebuilt**: fresh `./build.sh` launched **2026-11-11 11:11** — PID `logs/batch_knowledge.pid` = **18777** (parent spawn 1843), log `logs/batch_knowledge.log`, `esm_post=if_bad`, gentle trims only

### November 21, 2026: GitHub publication + docs
- Repo: https://github.com/IRSINGH27/AgenticAI_for_better_MSA (Apache-2.0 LICENSE from GitHub, merged keeping local README)
- Docs added: `FlowChart.md` (8 Mermaid diagrams, 0/A-G, paren-in-subgraph parse fixed, validated 8/8 via mermaid-cli), `ContactPairMapping.md` (C1-C5 sources, U1-U10 uses), `REPO_DESCRIPTION.md`
- README: "Why this pipeline" (ESM scores residues not gaps; indels = signal in deep phylogeny), documentation tables
- `.gitignore` hardened: knowledge/, logs/, benchmark/results/, WORKSTATION_*, LINKEDIN_POST.md; `.gitkeep` placeholders on remote for data/models/knowledge/logs/tmp/pipeline

### November 27, 2026: Benchmark harness + ESM fix + KB env overrides (commits `de5ee2d`, `5874f08`, `0d2a6a3`)
- New conda env **`bench`** (py3.11, numpy/scipy/pandas/matplotlib/sklearn + optuna)
- `benchmark/`: `PLAN.md`, `README.md`, `env.yml`, `setup.sh`, `download_data.sh`, `sp_tc.py` (SP/TC scorer, qscore-style lowercase masking, `--selftest` 5/5), `bench_runner.py` (mafft/muscle/pipeline, timeout+killpg, resume JSONL), `pipeline_case.py` (pipeline under AI env), `opt_tune.py` (Optuna random/tpe), `report.py`
- Data: Edgar `bench.tar.gz` → `benchmark/data/bench1.0/` (bali3 = BAliBASE v3 386 cases + **qscore/ oracle**: 13 methods × 386 cases SP+TC; bali3pdb, prefab4, ox, oxx, sabre)
- ESM fix (`de5ee2d`): `esm_aligner._star_align` reindex bug collapsed alignments to ~4 cols (rows diverged → `zip(*rows)` truncated); rewritten with merge-based remap → 30/30 tests
- KB/log isolation (`5874f08`): `MSA_KNOWLEDGE_DIR` / `MSA_LOGS_DIR` env overrides in config/rag_store/rag_retrieve/tfidf_sparse/rag_advanced/logger
- First results (10 bali3 cases × 3): mafft SP 0.670 / muscle 0.728 / pipeline 0.147 — **pipeline's ESM probe (gap∈[0.12,0.40] → esm2) hurts BAliBASE** (rule-driven, not LLM)
- Batch knowledge (PID 974303, started Nov 16) **killed on request 2026-11-28**; sidecar ≈818 families; Ollama not running

### November 28, 2026: P0 — branch isolation, KB backup, report rewrite (current sprint)
**Plan (approved): learn the decision policy from BAliBASE SP/TC; keep the MSA-runs KB as a side channel for warm start on novel sequences.**
- **P0.0 git isolation**: tag `baseline-pre-bali` = `0d2a6a3` (last known-good main); **all new work on branch `feat/balibase-learned-policy`** (main frozen); `.gitignore` += `backups/`, `knowledge_learn/`, `logs_learn/`
- **P0.1 KB backup**: `backups/knowledge_20261128_0959/` (160M, all 5 `.gz` pass `gzip -t`) — restore with `cp -a backups/knowledge_20261128_0959/* knowledge/`
- **P0.2 `src/benchmark/report.py` rewritten**: header w/ timestamp + row counts, leaderboard (mean+median runtime, gap%, aln_len, input_len), best result callout, conserved/diverse split via `info/pctids.txt` (≥30% id vs <30%), by-class table (ref11..ref50), correlations `--corr`, CSV `--csv`, full column glossary
- **KB isolation for learning runs**: `export MSA_KNOWLEDGE_DIR=knowledge_learn MSA_LOGS_DIR=logs_learn` (dirs created; main `knowledge/` stays pristine)
- **Learning plan (P1-P6)**: P1 labels/features/split (qscore oracle + class from case id, group BB/BBS by base ID, 60/20/20 seed 42) → P2 `sweep.py` (no LLM: 5 MAFFT strategies/muscle/esm2/trims/combos; cheap 386 + ESM stratified ~120) → P3 `learn_policy.py` + `evaluate.py` → `knowledge/bali_policy.json` + snapshot `benchmark/policies/` → P4 Store B: `sequence_type` in experiments, `type_stats.toon.gz`, type-aware warm start → P5 `policy=heuristic|bali|learned` + prompt blocks (BALIBASE POLICY / WARM START precedence) → P6 per-class report
- **Locked decisions**: group BB/BBS by base ID; ESM on ~120 cases; LLM stays production decider (`policy="bali"`), policy-only for sweeps; SP/TC-preserving trim; gentle-trim whitelist unchanged
