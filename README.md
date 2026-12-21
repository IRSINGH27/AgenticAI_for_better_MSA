# AI-Powered Iterative MSA Pipeline

An intelligent multiple sequence alignment pipeline that uses ESM-2 embeddings, LLM-driven decision making, and a RAG-based learning system to iteratively improve protein alignments.

## The full report

**[PIPELINE_REPORT.md](PIPELINE_REPORT.md) is the single document for the whole
pipeline** — what Agent A (the aligner-chooser) and Agent B (the trimmer) do, what
each learned, every statistic we measured (held-out test, overfitting audit,
cluster-bootstrap CIs, Wilcoxon + Holm, effect sizes, power/MDD, the benchmark
leaderboard), the metric definitions, the environment and the open items.

Headline numbers: Agent A on the held-out test → **SP 0.9040** vs 0.8956 for fixed
`mafft --auto` (oracle 0.9141, regret 0.0102); Agent B (trimming, tree-based) →
the learned policy answers *none* almost always, because every trimmer that
changes the tree makes it significantly worse.

## Results at a glance

### Agent A — aligner-chooser (frozen)

Learned from BAliBASE SP/TC ground truth on the train+dev families:
`id_cut 0.45 → muscle:align`, `gap_cut 0.40 → muscle:align`, Hill cutoffs
searched but **inactive**, trimming/ESM probing **inactive**; class table:
ref11/12/30/50 → `muscle:align`, ref20 → `mafft:--auto`, ref40 → `mafft:--globalpair`.

**Held-out test** (76 cases, never swept, no SP/TC ever seen):

| metric | policy | `mafft --auto` | delta |
|---|---|---|---|
| SP | **0.9040** | 0.8956 | **+0.0084** |
| TC | **0.6452** | 0.618 | +0.027 |
| W/T/L | | | 40 / 8 / 28 |
| steps per case | 1.92 | 1.00 | |
| runtime per case | 19.4 s | 1.7 s | |
| oracle / regret | 0.9141 / **0.0102** | | |

Per class: ref11 **+0.0435**, ref50 +0.0110, ref20 +0.0073, ref12 +0.0001, ref40 −0.0037, ref30 −0.0104.

**Overfitting audit**: 0 of 76 test cases inside the supervision data · no oracle
fields for test cases · 5-fold CV of the threshold selection: in-sample 0.8847 vs
held-out 0.8845 (**gap +0.0001**) · out-of-sample mode comparison: thresholds
0.8845, class 0.8840, tree 0.8802, always-muscle 0.8846 · external dataset
(SABRE, test-only): the learned policy equals MUSCLE exactly (SP 0.740 / TC 0.552)
at 7.7 s/case vs the previous LLM loop's 204 s/case.

**Measured vocabulary** (11 aligner actions, train+dev SP): `muscle:align` 0.8846 ·
`muscle:super5` 0.8681 · `mafft:--auto|--op 2 --ep 0.123` 0.8672 ·
`mafft:--auto` 0.8643 · `mafft:--globalpair|--op 2 --ep 0.123` 0.8563 ·
`mafft:--globalpair` 0.8547 · `mafft:--localpair|…` 0.8434/0.8431 ·
`mafft:--genafpair|…` 0.8288/0.8287 · `mafft:--retree 1` 0.8070

### Agent B — trimmer (tree-based, never touches BAliBASE)

Learns from real trees (Open_Orthobench, 60 families, 6 replicates, 13 candidate
trims). **Three metrics**: `nRF` (topology distance), `1 − mantel` (distance
statistic over patristic matrices), and the **weighted composite**
`0.8·nRF + 0.2·(1−mantel)/2` — bounded ≤ 1, 0 only when both are 0. The weight
is hyper-tuned (AUC vs the tree outcome **0.9316**; the old unweighted geometric
mean scored 0.7468). The **tree-level composite decides** the labels; the
log-likelihood is reported (they disagree in 71–123 cases per candidate).

| candidate | Δ split recovery vs `none` | 95 % CI (cluster bootstrap) | p (Holm) | labels better/similar/worse | deleted-column lnL |
|---|---|---|---|---|---|
| `bmge_default` | −0.0711 | [−0.0944, −0.0491] | 3.8e-07 | 71 / 56 / 233 | −7055 |
| `trimal_automated1` | −0.0454 | [−0.0602, −0.0305] | 1.0e-06 | 96 / 37 / 227 | −7058 |
| `trimal_gappyout` | −0.0123 | [−0.0190, −0.0058] | 9.5e-04 | 123 / 57 / 180 | −4170 |
| 9 `esm_trim_*` variants | ±0.0000 | [0, 0] | — | ~1 / ~359 / ~1 | ~0 |

The learned rule trims on **2 %** of rows (nested CV, Δ recovery −0.0153
[−0.0228, −0.0057]) and **5 %** on the held-out test (504 rows, scored once).
Per-case oracle headroom **+0.0299** — real headroom, but not predictable from the
observables (dev AUC 0.53). **Verdict: on this data, do not trim.**

### Benchmark leaderboard (same cases for every method)

| method | dataset | n | SP | TC | sec/case |
|---|---|---|---|---|---|
| mafft | bali3 | 10 | 0.670 | 0.443 | 1.7 |
| muscle | bali3 | 10 | 0.728 | 0.529 | 1.5 |
| pipeline (previous LLM loop) | bali3 | 8 | 0.145 | 0.034 | 133.1 |
| **pipeline (learned policy)** | bali3 | 10 | **0.728** | **0.529** | **9.9** |
| pipeline (LLM + policy in prompt) | bali3 | 8 | 0.515 | 0.290 | 172.0 |
| mafft | sabre | 40 | 0.736 | 0.539 | 1.3 |
| muscle | sabre | 40 | 0.740 | 0.552 | 1.3 |
| **pipeline (learned policy)** | sabre | 40 | **0.746** | **0.559** | **7.9** |
| **pipeline (decision engine: LLM + the learned evidence)** | sabre | 40 | **0.747** | **0.561** | 190.4 |
| pipeline (previous LLM loop) | sabre | 28 | 0.651 | 0.443 | 204.0 |

The deterministic learned policy matches the best fixed aligner while the LLM loop
is slower and worse. SABRE (SABMark v1.65-derived) is **test-only**: the
evaluation runs with an isolated knowledge base (the shipped one is asserted
unchanged) and the policies are pinned read-only. The decision engine is the
best of the four arms there (SP 0.747 / TC 0.561) and **+0.096 SP** above the
previous LLM loop.

### Reports to read

| report | content |
|---|---|
| **[SLIDE_STATS.md](SLIDE_STATS.md)** | **slide-ready stats for both agents** — separate tables per agent, train/dev/test rows, column glossary, the two verdicts |
| **[BENCHMARK_STATS.md](BENCHMARK_STATS.md)** | **every benchmark statistic in one file** — held-out test, overfitting audit, full leaderboard, Agent B tables, composite sweep, tree-free proxy validation + the two-arm trimming comparison, not-run items, raw-artifact index |
| [PIPELINE_REPORT.md](PIPELINE_REPORT.md) | the full pipeline, both agents, narrative + methods, the metric reference, the environment, open items |
| [agent_b/reports/](agent_b/reports/) | per-phase: tools & flags, skeleton, metric design, synthetic dry run, ESM trimmer, tree validation, phase-6 results, composite tuning |
| [report.txt](report.txt) | the benchmark leaderboard (source for BENCHMARK_STATS §4) |
| [reports/pfam_testset_report.md](reports/pfam_testset_report.md) | the full pipeline on 100 real Pfam families — LLM + learned policy, ESM-2, Agent B, trees |
| [REVIEW_BRIEF.md](REVIEW_BRIEF.md) | reviewer brief: invariants, likely flaws, open questions |
| [agent_b/SPEC.md](agent_b/SPEC.md) | Agent B's brief and implementation status |

---

## Why this pipeline

ESM and other protein language models are trained on residue sequences — they score *what residues are there*, not *where gaps belong*. In deep phylogeny the situation gets worse: with ancient, divergent sequences there are **a lot of gaps**, and nobody can tell which are **noise** (misalignment artifacts) and which are **signal** (true insertions/deletions — indels with real evolutionary meaning). Language-model scoring alone is blind to this distinction, and aggressive trimming deletes both noise and signal indiscriminately.

This pipeline is built specifically to attack that problem:

- **Gentle-only trimming** (`-gappyout` / `-automated1`; `-strict`/`-nogaps` banned) so gap/indel columns are never wiped wholesale
- **Indels treated as signal by default** — a column is only removed when the gap evidence says it's noise, not because it's gappy
- **ESM used selectively** (probing, post-correction, conservation cross-checks) to inform decisions *about* gaps, not to replace gap-aware metrics like Hill numbers and gap fraction
- **A learning layer** that remembers which strategy preserved the right gaps on similar families before

The goal: in gap-heavy deep phylogenies, keep the indel signal, shed the noise — and learn from every family which one is which.

## Features

- **3-Tool Auto-Switch**: MAFFT ↔ MUSCLE ↔ ESM-2 alignment with intelligent switching
- **ESM-2 Integration**: Protein embeddings for alignment scoring and residue-level similarity
- **ESM Post-Alignment Analysis**: Optional per-residue probability/conservation analysis with gap refinement (`--esm-analysis`, `--esm-refine-gaps`, `--esm-alpha`); `--esm-post always|if_bad|off` controls post-correction after the main pipeline
- **Hill Numbers**: Multi-scale column diversity scoring (q0, q1, q2)
- **LLM Controller**: Ollama-powered AI agent for real-time alignment decisions
- **LLM resilience**: generation capped at 200 tokens (`num_predict`); if Ollama times out the pipeline falls back to a safe rule-based decision instead of failing the family
- **Per-tool flag validation**: LLM `extra_args` are whitelisted per tool (MAFFT flags can never leak into a MUSCLE run)
- **Trimal gentle-only**: Trim limited to `-gappyout` / `-automated1` (rotated). `-strict`/`-strictplus`/`-nogaps` are banned — they delete gap/indel columns
- **MUSCLE maxiters**: `-maxiters` passed to every MUSCLE run, clamped to ≥1000; MAFFT `--maxiterate` also clamped to ≥1000
- **RAG Learning**: Knowledge base stores successful experiments for warm start
- **ESM gap probing**: During learning, one ESM-2 try per family when gap ∈ [0.12, 0.40] (unlimited seqs); band success rates stored in `esm_gap_stats.toon.gz` and a learned “ESM works when gap > X” threshold feeds rules + the LLM prompt (`--tools` / `--dashboard` show the band table)
- **ESM post-correction learning**: Build and test both use `esm_post=if_bad` — refine only when gap still &gt;0.12 after the pipeline and the band is not learned-AVOID (empty stats → explore, so bad gaps still teach); `esm_post_stats.toon.gz` holds USE/AVOID/EXPLORE by band (`--tools` / `--dashboard`)
- **Warm start seeding**: Similar prior run (TF-IDF ≥ `-w`, default 0.8) seeds start tool/strategy (incl. direct ESM) and failed trim flags into the new run
- **Gzip knowledge base**: Experiments/stats stored as `.gz` via shell `gzip -c`/`gzip -dc` subprocess pipes
- **Sparse TF-IDF**: Efficient sequence similarity search for warm start matching
- **TOON Format**: Human-readable storage format for experiments and strategies
- **Batch Builder**: Safe knowledge base builder with signal handling, timeout enforcement, and gzip resume sidecar
- **Portable**: Works on any machine with path-independent scripts

## Requirements

- Python 3.11+
- Conda environments: `AI` (numpy, scipy, torch, transformers) and `seqTools` (mafft, muscle, trimal)
- Ollama with Llama3 model
- GPU recommended for ESM-2 inference (16GB+ VRAM)

## Installation

### Option 1: Quick Setup (Recommended)

```bash
# Clone or copy repository
cd AI

# Run setup script (creates conda environments from YAML files)
bash setup.sh        # Linux/Mac
setup.bat            # Windows
```

### Option 2: Manual Setup

```bash
# Create conda environments
conda env create -f envs/seqTools.yml
conda env create -f envs/ai.yml

# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3
```

## Usage

```bash
# Run pipeline on FASTA file
python run_pipeline.py input.fasta

# With options
python run_pipeline.py input.fasta -n 15 -t 0.02 -p 3 -w 0.85

# Write alignment, trimmed alignment, and trees to a directory
#   OUT/alignment.afa      final alignment (Agent A)
#   OUT/trimmed.afa        Agent B learned trimmer (column subset)
#   OUT/tree.nwk           IQ-TREE from the final alignment
#   OUT/trimmed_tree.nwk   IQ-TREE from the trimmed alignment
#   OUT/decision.json      trim action + reason + file list
python run_pipeline.py input.fasta --out-dir OUT

# With ESM post-alignment analysis (conservation comparison + column report)
python run_pipeline.py input.fasta -n 10 --esm-analysis

# ESM analysis + gap refinement (alpha scales gap penalties by ESM conservation)
python run_pipeline.py input.fasta -n 10 --esm-analysis --esm-refine-gaps --esm-alpha 2.0

# Decision policy (default: auto = bali when knowledge/bali_policy.json exists)
python run_pipeline.py input.fasta --policy auto       # -> bali if policy exists, else heuristic
python run_pipeline.py input.fasta --policy bali       # BALIBASE POLICY block in prompt, LLM decides
python run_pipeline.py input.fasta --policy learned    # learned policy alone, no LLM (fast)
python run_pipeline.py input.fasta --policy heuristic   # original rules -> LLM

# Build knowledge base
./build.sh                    # wipe knowledge/+logs/ then full batch (PID → logs/batch_knowledge.pid)
./build.sh --resume           # keep KB, resume
./build.sh --limit 50         # extra args pass through
python src/agent_a/build/build_knowledge.py --dry-run --limit 50

# Dashboard
python src/agent_a/report/dashboard.py stats
python src/agent_a/report/dashboard.py knowledge
python src/agent_a/report/dashboard.py search "your query"
```

## Portable Drive Setup

The project can run from a portable drive on any machine:

### What Goes on Portable Drive

| Item | Size | Notes |
|------|------|-------|
| `src/` | ~1MB | All code, by technical layer (Agent A, Agent B, the harness, the ops tools, the shared layer) |
| `data/pfam/families/` | ~11GB | 30,007 family files |
| `models/` | ~2.5GB | ESM-2 model |
| `envs/` | ~10KB | Conda YAML files |
| `knowledge/` | variable | Always stored as `.gz` (read/written via `gzip` subprocess) |
| Config files | ~10KB | README, setup scripts, etc. |

### What Stays Local

| Item | Why |
|------|-----|
| `knowledge/` | Active during experiments (experiments.jsonl.gz, strategy_stats.toon.gz, index) |
| `logs/` | Experiment logs |
| Conda environments | Created per-machine |

### Moving Between Machines

```bash
# 1. Copy portable drive to new machine
# 2. Setup conda environments
bash setup.sh

# 3. Run pipeline (knowledge base is always .gz — no manual (de)compression needed)
python run_pipeline.py input.fasta -n 10
```

## Project Structure

```
AI/
├── run_pipeline.py              # Main entry point
├── src/                             # the code, by technical layer
│   ├── shared/                      # the ESM layer + the workspace loader
│   │   ├── protein_embeddings.py    # ESM-2 embedding computation
│   │   ├── agent_a_shared.py       # the shared utility bridge
│   │   └── workspace.py            # the workspace loader (the prompt reads one)
│   ├── agent_a/                    # the aligner chooser
│   │   ├── core/                   # config, metrics, features, convergence, logger
│   │   ├── llm/                    # ai_controller, llm_core
│   │   ├── memory/                 # the knowledge base (rag_*, toon, tfidf, embeddings)
│   │   ├── align/                  # msa/muscle/esm/trimal runners, tree_runner, esm_analysis
│   │   ├── runtime/                # pipeline_loop, learned_policy
│   │   ├── build/                  # build_knowledge, clean_kb, pfamSep
│   │   ├── report/                 # dashboard, visualization, feedback_system
│   │   └── tests/                  # test_pipeline (126 checks)
│   ├── agent_b/                    # the trimmer
│   │   ├── core/                   # config, env, features, tree_eval, trimmers, trees, simulate
│   │   ├── runtime/                # decide, rag, llm_client, memory, esm_trimmer
│   │   ├── training/               # build_training_trees, label_dataset, train, thresholds
│   │   ├── evaluation/             # evaluate_holdout, report, proxy_*, phase1_validate
│   │   ├── cli/                    # run_workflow
│   │   └── tests/                  # 33 pytest checks
│   ├── benchmark/                  # the Agent A harness (sweep, split, learn_policy, ...)
│   └── ops/                        # the repo-level tools (the Pfam test set, the reports)
├── workspaces/                     # one markdown workspace per layer + index.yaml

├── envs/
│   ├── seqTools.yml             # Conda env for alignment tools
│   └── ai.yml                   # Conda env for Python deps
├── knowledge/                   # Knowledge base (.gz JSONL/TOON + sparse index)
├── data/
│   ├── pfam/
│   │   ├── families/            # 30,007 family .faa files
│   │   └── sample/              # 50 random families for testing
│   └── README.txt               # Data placement instructions
├── models/
│   ├── models--facebook--esm2_t33_650M_UR50D/  # ESM-2 650M model
│   └── README.txt               # Model placement instructions
├── logs/                        # Build logs and experiment logs
├── setup.sh                     # Linux/Mac setup script
├── setup.bat                    # Windows setup script
├── FlowChart.md                 # Full system flowcharts (Mermaid, 11 diagrams)
├── ALIGNMENT_SCORING.md         # Good/bad alignment scoring (Hill, Shannon, thresholds)
├── ContactPairMapping.md        # Contact-pair mapping ideas (protect contact regions from trim)
├── FutureUpdates.md             # Implementation roadmap
└── HANDOFF.md                   # Project handoff document
```

## Documentation

| Doc | What it covers |
|-----|----------------|
| **[SLIDE_STATS.md](SLIDE_STATS.md)** | **Slide-ready stats** — separate tables for Agent A and Agent B, train/dev/test splits, every column explained, verdict bullets |
| **[SLIDE_DIAGRAMS.md](SLIDE_DIAGRAMS.md)** | **Slide-ready mermaid diagrams** — the pipeline (Agent A, 4 policy modes), the learning loop (both agents), and the trimmer at runtime (Agent B) |
| **[workspaces/](workspaces/README.md)** | **the agent's map** — the repository by technical layer, one compact markdown workspace per layer, and `index.yaml` (the machine-readable map: task → workspace). The decision engine reads its context from `workspaces/05_runtime/` instead of a hardcoded rule script |
| **[BENCHMARK_STATS.md](BENCHMARK_STATS.md)** | **All benchmark statistics in one place** — held-out test, 5-fold CV, full leaderboard columns, SABRE cross-check, Agent B inferential tables, composite sweep, tree validation, not-run items, resolved contradictions, raw-artifact index |
| [FlowChart.md](FlowChart.md) | **How the AI works end-to-end** — 11 Mermaid diagrams: big picture, loop, decision engine (rules → LLM → overrides), tools, ESM, knowledge/RAG, batch build, reporting |
| [ALIGNMENT_SCORING.md](ALIGNMENT_SCORING.md) | Good vs bad scoring: gap fraction, Shannon conservation, Hill q0/q1/q2, thresholds |
| [ContactPairMapping.md](ContactPairMapping.md) | Ideas for contact-pair maps (MI / ESM attention) to protect contact regions from trimming |
| [src/benchmark/README.md](src/benchmark/README.md) | **BAliBASE benchmark harness** — SP/TC scoring, baselines, Optuna tuning, learned-policy plan |
| **[PIPELINE_REPORT.md](PIPELINE_REPORT.md)** | **The single narrative for the whole pipeline** — both agents, methods, the metric reference, open items (numbers: BENCHMARK_STATS.md) |
| [HANDOFF.md](HANDOFF.md) | Complete project handoff / architecture reference |
| [FutureUpdates.md](FutureUpdates.md) | Roadmap |
| [REVIEW_BRIEF.md](REVIEW_BRIEF.md) | **Review brief** — architecture, invariants, known flaws and open questions for a reviewer |
| [agent_b/README.md](agent_b/README.md) | **Agent B** — the trimming agent: contract, metrics, env, phases, rules |
| [agent_b/SPEC.md](agent_b/SPEC.md) | Agent B's brief and implementation status |
| [agent_b/reports/](agent_b/reports/) | Agent B phase reports (tools, skeleton, metrics, ESM trimmer) |

## Development

- **Concept & Architecture**: Human-designed (pipeline design, metric selection, tool integration strategy)
- **Implementation**: AI-assisted using OpenCode with MiMo v2.5 Free (`opencode/mimo-v2.5-free`)
- **Platform**: OpenCode CLI (https://opencode.ai)

## Metrics

The pipeline computes 14 alignment quality metrics (formulas and good/bad thresholds in [ALIGNMENT_SCORING.md](ALIGNMENT_SCORING.md)):
- Gap fraction, alignment length, sequence length
- SP-score, RMSE, sequence identity
- Column diversity (Shannon entropy, average product, and Hill numbers q0/q1/q2)
- Percentage of well-aligned columns

Full decision flow (rules, LLM, overrides) is diagrammed in [FlowChart.md](FlowChart.md).

## Benchmark (SP/TC ground truth)

Scores the pipeline against reference alignments instead of internal heuristics (gap/Hill only):

```bash
conda run -n bench python src/benchmark/bench_runner.py --dataset bali3 --method all --resume
conda run -n bench python src/benchmark/report.py --corr    # leaderboard + glossary + best result
conda run -n bench python src/benchmark/opt_tune.py --sampler tpe --trials 30 --resume
```

- **Datasets**: BAliBASE v3, PREFAB4, OXBench, SABRE (Edgar bench bundle) + `qscore/` reference scores from 13 published aligners (oracle baseline)
- **Metrics**: SP (sum-of-pairs) and TC (total column) vs reference; lowercase columns are non-assessment (qscore-compatible)
- **Report**: mean+median runtime, conserved (≥30% id) vs diverse (<30%) split, per-BAliBASE-class table (ref11..ref50), metric-vs-SP correlations, full column glossary

### Learned decision policy (BALIBASE supervised)

Runtime decisions for novel sequences cannot use SP/TC (no reference exists) —
the sweep's ground truth is spent once, at training time, on a policy of
observable rules:

```bash
python src/benchmark/split.py --dataset bali3          # group split (BB/BBS kept together)
python src/benchmark/features.py                       # input features + mafft probe
python src/benchmark/sweep.py --stage cheap            # SP/TC for every action, train+dev only
python src/benchmark/learn_policy.py --dataset bali3   # -> knowledge/bali_policy.json
python src/benchmark/order_study.py                    # where learned predictions may override
python src/benchmark/evaluate.py --workers 4           # held-out test split, actually runs tools
python src/benchmark/evaluate.py --oracle --workers 4  # + per-case ceiling (slow)
```

- **Policy contents**: class action table (ref11..ref50 → best tool/strategy),
  learned thresholds (identity/gap/Hill/trim/ESM), JSON decision trees
  (sequence type acc 78%, best action acc 68%), ESM delta-SP gap bands
- **Threshold learning** (`learn_policy.py`): coordinate search on the dev split
  (77 cases) over `id_cut`, `gap_cut`, `hill_cut`/`hill_metric`/`hill_tool`,
  `trim_gap`, `esm_gap` and the tool choices — every candidate rule set is
  simulated over the sweep rows and scored by ground-truth SP.
  `--thresholds-split train+dev` refits on all 310 non-test cases (measured:
  slightly *worse* on test, 0.9032 vs 0.9040 — the dev-fit ships).
- **Runtime** (`--policy`): `auto` (default) → `bali` when the policy file exists;
  `bali` puts it in the LLM prompt (policy as LLM-fallback); `learned` runs the
  policy alone — decisions use only gap/identity/features, never ground truth
- **What the agent does**: it is an **aligner-chooser** — it selects the best
  **tool + parameters** (e.g. `muscle:align`, `mafft:--globalpair|--op 2 --ep 0.123`)
  for the input and produces one alignment: probe → select → run → accept (at most
  two alignments). It does **not** refine, trim or use ESM: trimming and ESM
  refinement belong to a separate agent, and this policy exports their training
  signal (`trim.candidates`, `esm` band tables) so that agent can learn from it
  instead of re-running the sweep
- **Action vocabulary** (measured on all 310 train+dev cases): `muscle:align` 0.8846,
  `muscle:super5` 0.8681, `mafft:--auto|--op 2 --ep 0.123` 0.8672,
  `mafft:--auto` 0.8643, `mafft:--globalpair|--op 2 --ep 0.123` 0.8563,
  `mafft:--globalpair` 0.8547, `mafft:--localpair|…` 0.8434/0.8431,
  `mafft:--genafpair|…` 0.8288/0.8287, `mafft:--retree 1` 0.8070 — the parameter
  variants win ~30 % of cases as the per-case best action and raise the oracle by
  +0.0030
- **Held-out test** (76 cases, never swept): SP 0.9040 vs 0.8956 for fixed
  `mafft --auto` (+0.0084, W/T/L 40/8/28), TC 0.6452 vs 0.618 (+0.027),
  1.92 steps/case, 19.4 s/case; oracle ceiling 0.9141 → regret 0.0102;
  per-class deltas ref11 +0.044, ref50 +0.011, ref20 +0.007, ref12 +0.000,
  ref40 −0.004, ref30 −0.010; final tool choice `muscle:align` on 70/76 cases
- **What the data says**: Hill-number cutoffs were searched but learned as
  inactive (identity/gap rules already cover the decisions), ESM probing and
  ESM post-refinement are learned *avoid* (no band with measured SP gain), and
  trimming never pays — the policy is deliberately conservative


## Agent B — trimming decision (separate agent, separate env)

Agent A (this repo's `src/agent_a/` + `knowledge/bali_policy.json`) is **frozen**: it is an
aligner-chooser that selects the best tool + parameters and produces one alignment
(probe → select → run → accept). Trimming and ESM refinement moved to **Agent B**,
which lives in its own package and its own environment.

| | Agent A (frozen) | Agent B |
|---|---|---|
| package | `src/agent_a/`, `knowledge/bali_policy.json` | `src/agent_b/`, `knowledge/sim_trim_policy.json` |
| decision | tool + parameters for one alignment | `none` / `trimal_gappyout` / `trimal_automated1` / `bmge_default` / `esm_trim` |
| env | AI env (ESM) + `seqTools` (aligners) | `seqTools` (all tools: IQ-TREE 2, BMGE, trimAl, DendroPy, scikit-learn, torch/transformers) |
| LLM | ollama `llama3` (bali mode) | ollama `qwen3.5:4b`, own client, `keep_alive: 0` (unloads after each call) |
| RAG | `knowledge/*.toon.gz` + TF-IDF | `agent_b/rag_store/trim_observations.jsonl` (train families only) |
| import rule | — | may import only `protein_embeddings` / `extended_metrics` / `feature_extract`; **never** Agent A's decision layer, never Agent A's policy file (enforced by `src/agent_b/tests/test_import_boundary.py`) |

```bash
# Agent B tool verification (writes agent_b/results/tool_versions.txt)
conda run -n seqTools python src/agent_b/evaluation/verify_tools.py

# Agent B tests (column-subset, import boundary, do-nothing, split leakage)
conda run -n seqTools python -m pytest agent_b/tests -q

# Agent A (unchanged, frozen)
python src/benchmark/learn_policy.py --dataset bali3 --esm --thresholds-split dev
python run_pipeline.py --policy learned <input.fasta>
```

**How Agent B judges a decision (trees only, no BAliBASE):** sequences are
simulated on real trees, Agent A aligns them, and every candidate trimming
strategy is scored by what happens to the *inferred tree*:

| component | meaning | direction |
|---|---|---|
| `nRF` | RF distance / (n−3) | 0 = same topology |
| `d_mantel` | 1 − r, r = Pearson correlation of the two trees' patristic distance matrices (branch lengths as inferred) | 0 = same distances |
| `composite` | **0.8·nRF + 0.2·d_mantel/2** (d_mantel = 1 − r ∈ [0,2], so the full signed Mantel range is used) | **0 = perfect (best)** |
| `ARI` | chance-corrected bipartition overlap | 1 = identical |
| `split_recovery` | fraction of the reference's splits recovered | 1 = identical |
| `dlnl_site` | lnL(generating topology \| alignment) per site vs the `none` baseline (`iqtree2 -te`) | **positive = signal preserved (primary)** |

Decisions are labelled *better / similar / worse* against the `none` baseline
(ε tuned on dev; both signals must agree for *better*), and the **Mantel
permutation test is deliberately not used** — it is invalid for tree comparison
(Guillot & Rousset 2013). See `agent_b/README.md`.

Status: Phases 0, 2, 4, 5 are done and Phase 3's metric layer is implemented
and tested — see `agent_b/reports/`. Phase 1 (tree-folder validation) and the
real pilot wait for the tree folder (`trainingTrees/<family>/original_tree/*.nwk`),
then Phase 6 trains the per-candidate models.

## Knowledge Base Builder

The `build_knowledge.py` script safely processes Pfam families to populate the knowledge base:

- **Signal handling**: SIGINT/SIGTERM for graceful shutdown
- **Timeout enforcement**: Kills stuck pipelines after timeout
- **Child cleanup**: Kills mafft/muscle/trimal subprocesses on shutdown
- **Resume support**: Skips already-processed families via gzip sidecar (`knowledge/processed_families.txt.gz`)
- **Min sequences filter**: Skips families with < N sequences (default: 10)
- **Dry-run mode**: Preview families without processing

```bash
# Preview what would be processed
python src/agent_a/build/build_knowledge.py --dry-run --limit 100

# Fresh full build (wipes knowledge/+logs/, records PID)
./build.sh

# Resume after interrupt / Ollama restart
./build.sh --resume

# Check status
ps -p $(cat logs/batch_knowledge.pid)
grep -E "OK:|FAILED:" logs/batch_knowledge.log | tail -10

# If FAILED lines show Ollama "Read timed out": restart Ollama, then resume
sudo systemctl restart ollama
./build.sh --resume
```

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE).
