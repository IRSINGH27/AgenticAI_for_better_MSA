# Slide diagrams — pipeline, learning & trimmer

Three wide (left-to-right) mermaid diagrams for slides. Numbers are checked
against the artefacts; the exhaustive source is [BENCHMARK_STATS.md](BENCHMARK_STATS.md),
the compact numbers sheet is [SLIDE_STATS.md](SLIDE_STATS.md).

**Division of labour:** Agent A picks the aligner and never trims —
trimming is Agent B's job (Diagram 3). The only exception is the legacy
`--policy heuristic` mode, which keeps an in-loop trim.

**How to get them into PowerPoint**

1. Copy one ```mermaid block into [mermaid.live](https://mermaid.live) (or a
   PowerPoint Mermaid add-in).
2. Export **PNG at 2×** (or SVG) → *Insert → Pictures*. Background: white for
   light slides, or pick *Dark* in mermaid.live for dark slides.
3. Keep each block on its own slide — all are drawn wide on purpose
   (16:9 friendly).

---

## Diagram 1 — One run of the pipeline (Agent A: the aligner chooser)

```mermaid
flowchart LR
  subgraph IN["1  INPUT"]
    FA(["Query FASTA<br/>protein family"])
  end

  subgraph PROBE["2  PROBE + MEASURE"]
    P[["probe align<br/>mafft --auto"]]
    M[["metrics<br/>gap  identity  conservation  Hill q1"]]
  end

  subgraph DEC["3  DECIDE - 4 policy modes"]
    ROUTE{"--policy<br/>which mode?"}
    MA["auto<br/>bali if policy file loads,<br/>else heuristic"]
    MH["heuristic<br/>rules first, LLM second"]
    MB["bali<br/>LLM decides,<br/>policy injected as prompt block"]
    ML["learned<br/>policy decides alone,<br/>no LLM"]
    RULES[["rule engine R1-R6<br/>gap / identity / tool streak"]]
    LLM[["Ollama llama3:8b<br/>JSON out, 3 attempts"]]
    POL[["learned policy<br/>knowledge/bali_policy.json"]]
  end

  subgraph ACT["4  ACT + RECORD"]
    TOOLS[["tools<br/>MAFFT  MUSCLE  ESM-2"]]
    ACTION{"action<br/>accept  refine  change_tool<br/>change_strategy"}
    ESM[["ESM-2 post + conservation analysis<br/>gate: always / if_bad / off"]]
    STORE[("knowledge/experiments.jsonl.gz<br/>+ strategy / ESM stats")]
    OUT["outputs<br/>alignment.afa  tree.nwk<br/>decision.json<br/>+ trimming done by Agent B (diagram 3)"]
  end

  FA --> P
  P --> M
  M -->|not converged| ROUTE
  ROUTE --> MA
  ROUTE --> MH
  ROUTE --> MB
  ROUTE --> ML
  MA -.->|policy file loads| LLM
  MA -.->|no policy file| RULES
  MH --> RULES
  MB --> LLM
  ML --> POL
  RULES -->|no rule hit| LLM
  LLM -->|invalid JSON / timeout| POL
  RULES -->|chosen| TOOLS
  LLM -->|chosen| TOOLS
  POL -->|chosen| TOOLS
  TOOLS --> ACTION
  ACTION -->|refine / change_tool / change_strategy| M
  ACTION -->|accept, gap below 0.15| ESM
  ESM --> STORE
  STORE --> OUT

  classDef tool fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
  classDef dec fill:#fef3c7,stroke:#b45309,color:#0f172a
  classDef know fill:#dcfce7,stroke:#15803d,color:#0f172a
  classDef esm fill:#ede9fe,stroke:#6d28d9,color:#0f172a
  class P,TOOLS,ACTION,OUT,M tool
  class ROUTE,MA,MH,MB,ML,RULES,LLM dec
  class POL,STORE know
  class ESM esm
```

**What the loop is:** every iteration re-aligns, re-measures, and asks the
decision engine for the next action. `refine` / `change_tool` / `change_strategy`
go back around; `accept` (or the convergence gate — stability over `patience`
rounds within `tolerance`, defaults 0.001 / 3 / max 10 iterations) ends it.
Note the learned policy path *selects once* and never enters this loop.

**Agent A never trims.** Its action vocabulary is `accept · refine ·
change_tool · change_strategy` only — the prompt block even instructs the LLM
*"do NOT trim (a separate agent trims)"*. Trimming belongs to Agent B
([Diagram 3](#diagram-3--agent-b-the-trimmer-at-runtime-one-run)). The only
exception is the legacy `--policy heuristic` mode, whose rule 6 / safe
fallback can still emit an in-loop `trim -gappyout`.

**The 4 policy modes** (`--policy`, default `auto`):

| mode | who decides | speed |
|---|---|---|
| `auto` | resolves to `bali` if `knowledge/bali_policy.json` loads, else `heuristic` | — |
| `heuristic` | rule engine R1–R6 first, LLM second, safe fallback last | slow (LLM) |
| `bali` | LLM decides with the learned policy injected into the prompt; learned policy is the fallback if the LLM fails | slow (LLM) |
| `learned` | learned policy alone, no LLM call | fast, deterministic |

**Numbers for the slide (held-out TEST, 76 cases):**

| | policy | `mafft --auto` |
|---|---|---|
| SP | **0.9040** | 0.8956 |
| TC | 0.6452 | 0.6180 |
| decisions / case | 1.92 | 1.00 |
| wall time / case | 19.4 s | 1.7 s |

Oracle 0.9141 → **regret 0.0102**. Probe is a single `mafft --auto` pass; the
policy then selects once (no refine loop) from the 11-action vocabulary.

---

## Diagram 2 — How it learns (both agents, side by side)

```mermaid
flowchart LR
  subgraph AGA["AGENT A  -  aligner chooser  (supervised by BAliBASE SP / TC)"]
    A1["BAliBASE bali3<br/>310 cases: 233 train / 77 dev / 76 test"]
    A2[["sweep every action<br/>11 actions, scored on SP"]]
    A3[["coordinate search on DEV<br/>objective = mean SP"]]
    A4[["class table + 2 decision trees<br/>+ thresholds"]]
    A5[("knowledge/bali_policy.json")]
    A6["runtime<br/>probe - select - accept"]
    A1 --> A2
    A2 --> A3
    A3 --> A4
    A4 --> A5
    A5 --> A6
  end

  subgraph AGB["AGENT B  -  trimmer  (supervised by real trees, never BAliBASE)"]
    B1["Open_Orthobench<br/>60 families - 360 records - 4680 rows"]
    B2["Agent A aligns each simulation"]
    B3["13 actions: none + 12 trim candidates<br/>trimAl x2  BMGE  ESM grid x9"]
    B4[["IQ-TREE 2 per candidate<br/>LG+G  -fast  -alrt 1000"]]
    B5["score vs the generating tree<br/>0.8 nRF + 0.2 (1 - mantel)/2"]
    B6["labels better / similar / worse<br/>+ per-candidate threshold tau"]
    B7[("knowledge/sim_trim_policy.json")]
    B8["runtime<br/>trim only if predicted gain over tau"]
    B1 --> B2
    B2 --> B3
    B3 --> B4
    B4 --> B5
    B5 --> B6
    B6 --> B7
    B7 --> B8
  end

  subgraph FB["FEEDBACK  -  self-supervised, feeds both"]
    F1[("knowledge/experiments.jsonl.gz<br/>+ strategy / ESM / type stats")]
    F2["warm start - RAG context<br/>- ESM band hints"]
    F3["next run"]
    F1 --> F2
    F2 --> F3
    F3 -.-> F1
  end

  A6 -.-> F1
  B8 -.-> F1
  F2 -.-> A6

  classDef know fill:#dcfce7,stroke:#15803d,color:#0f172a
  classDef run fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
  classDef learn fill:#fef3c7,stroke:#b45309,color:#0f172a
  class A5,B7,F1,F2 know
  class A6,B8,F3 run
  class A2,A3,A4,B4,B5,B6 learn
```

**Track A — Agent A (offline, supervised).** Sweeps all 11 actions over
BAliBASE train+dev (310 cases, test never touched), fits the thresholds on
**DEV** by coordinate search maximising mean SP, exports a per-class action
table plus two decision trees (max depth 5, min leaf 10) into
`knowledge/bali_policy.json`. Runtime then picks with observables only
(gap / identity / conservation / Hill) — SP and TC never enter at runtime.

**Track B — Agent B (offline, supervised by trees, no BAliBASE).** Takes real
trees from Open_Orthobench (60 families), simulates sequences, lets Agent A
align them, tries 13 actions, and scores each trimmed alignment against the
**generating tree** with IQ-TREE 2. The label is `better / similar / worse`
the scorer is the composite `0.8·nRF + 0.2·(1−mantel)/2`
(AUC 0.9316, 92.2 % agreement with the lnL verdict), and each candidate gets a
threshold τ. Family-level split: 39 train / 14 dev / 7 test.

**Feedback band.** Every finished run appends to `knowledge/experiments.jsonl.gz`
and the stats stores; the next run reads them as warm start, RAG context and
ESM band hints. This loop is self-supervised and works in both `heuristic` and
`bali` modes — it is what makes the system improve without new labels.

**Numbers for the slide:**

| Agent A (BAliBASE) | | Agent B (tree supervision) | |
|---|---|---|---|
| train / dev / test | 233 / 77 / 76 | families / rows | 60 / 4680 |
| objective | mean SP on DEV | scorer | `0.8·nRF + 0.2·(1−mantel)/2` |
| thresholds fit | `id_cut 0.45`, `gap_cut 0.40` | composite AUC | 0.9316 |
| best fixed action | `muscle:align` (0.8787) | 5-fold CV trim rate | 2.1 % |
| test Δ SP vs auto | **+0.0084** | 5-fold CV Δrec | −0.0153 [−0.0228, −0.0057] |
| test regret | 0.0102 | test trims | 24 / 504 rows (5 %), Δrec −0.0087 |

---

## Diagram 3 — Agent B: the trimmer at runtime (one run)

```mermaid
flowchart LR
  subgraph IN3["1  INPUT"]
    ALN(["alignment.afa from Agent A<br/>+ original FASTA"])
    CALL["decide()<br/>use_llm=False  use_rag=True"]
    ALN --> CALL
  end

  subgraph FEAT["2  FEATURES  (alignment only - no tree, no reference)"]
    OBS[["12 observables<br/>gap profile  conservation<br/>run structure  n_cols  n_rows"]]
    RAGB["RAG block (optional)<br/>5 nearest train observations"]
    LLMB["LLM feature (optional)<br/>qwen3.5:4b, one call, keep_alive=0"]
    OBS --> COMB["13-feature vector"]
    RAGB --> COMB
    LLMB --> COMB
  end

  subgraph DEC3["3  DECIDE  -  predicted tree gain vs threshold"]
    MODELS[["outcome_models.joblib<br/>12 GradientBoostingRegressor<br/>6 with a model, 6 empty"]]
    SIG["signal: predicted d_recovery<br/>(split recovery vs the none baseline)"]
    TAU{"per candidate tau<br/>margin = pred - tau"}
    WIN["widest positive margin wins<br/>trim candidate X"]
    NONE["none  =  keep the alignment"]
    MODELS --> SIG --> TAU
    TAU -->|positive margin| WIN
    TAU -->|no positive margin| NONE
  end

  subgraph ACT3["4  ACT + SAFETY NET"]
    APPLY[["apply the chosen trimmer<br/>trimAl -gappyout / -automated1<br/>BMGE  |  ESM-2 grid x9"]]
    CHECK{"column subset?<br/>same rows, every row a subsequence"}
    KEEP["rejected -> keep untrimmed"]
    TRIMMED[("trimmed.afa  +  trimmed_tree.nwk<br/>decision.json")]
    APPLY --> CHECK
    CHECK -->|no| KEEP
    CHECK -->|yes| TRIMMED
    NONE --> TRIMMED
    KEEP --> TRIMMED
  end

  CALL --> OBS
  CALL -.-> RAGB
  CALL -.-> LLMB
  COMB --> MODELS
  WIN --> APPLY
  TRIMMED --> DONE(["next: tree inference<br/>tree.nwk  vs  trimmed_tree.nwk"])

  classDef tool fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
  classDef dec fill:#fef3c7,stroke:#b45309,color:#0f172a
  classDef know fill:#dcfce7,stroke:#15803d,color:#0f172a
  class CALL,OBS,COMB,APPLY,KEEP,ALN,DONE tool
  class MODELS,SIG,TAU,WIN,NONE,CHECK dec
  class TRIMMED,RAGB know
```

**What happens:** the finished alignment goes to Agent B. Features come from
the alignment only — `decide()` takes no tree and never imports the tree
scorer, so there is no ground truth at decision time. For each of the 12
candidates a regressor predicts the tree-gain delta; the winner must clear its
own τ with a **strictly positive margin**, otherwise the answer is `none`.
Every trim must be a **column subset** or it is rejected; any exception
degrades to `none` — the pipeline can never fail because of Agent B.

**Runtime knobs** (Agent B has no `--policy` flag; these are `decide()`
arguments and env vars):

| knob | default in production | what it does |
|---|---|---|
| `use_llm` | **False** (`run_pipeline.py:38`) | `True` adds one `qwen3.5:4b` call (≤180 s) as 2 extra features. The LLM only ever adds *features* — it never decides. |
| `use_rag` | **True** | adds 4 RAG features from the 5 nearest train observations. Note: models were trained with `use_rag=False`, so this block is constant, not signal. |
| `AGENTB_POLICY` | `knowledge/sim_trim_policy.json` | swap the policy file (τs, model path, candidates). |
| `MSA_ESM_DEVICE` | `cpu` in workflows | ESM falls back to CPU on the shared 4 GB GPU. |

**4 GB GPU memory policy:** `qwen3.5:4b` is called with `keep_alive=0` (released
after every call), Agent A's `llama3` is stopped once Agent A is done, and ESM
runs on CPU — the three never hold VRAM together.

**Numbers for the slide:**

| | |
|---|---|
| candidate set | 13 actions = `none` + 2 trimAl + 1 BMGE + 9 ESM grid |
| with outcome models | 6 of 12 (the rest: not enough signal) |
| nested-CV (5 folds) | trims **2.1 %** of rows, Δrec **−0.0153** [−0.0228, −0.0057] |
| held-out test (7 families) | trims 24 / 504 rows (**5 %**), all `esm_trim_g50_q40`, Δrec **−0.0087** |
| verdict | answers `none` for **346 / 355** cases → *do not trim* |
| per-case oracle headroom | **+0.0299** Δrec — real, but the observables predict it at **AUC 0.53** (chance) |
| aggressiveness | ESM grid removes **0.8 %** of columns vs **88 %** for `trimAl -gappyout` |

τ is a **Δ split-recovery threshold** (e.g. 0.1497 for `trimal_gappyout`),
not a probability. The honest headline: the oracle says trimming *could* help
per case, but nothing in the observables predicts *when* — so the rule
correctly answers `none` almost always.

**Three experiments (2026-12-08) that pin the verdict down** — see
[BENCHMARK_STATS.md §9b](BENCHMARK_STATS.md):

| question | answer |
|---|---|
| can anything predict the trim outcome **without a tree**? | **no** — every tree-free rule is ≤ 0 on dev (best −0.0013), the oracle is **+0.0354** [+0.0212, +0.0543]; the proxies raise the AUC 0.604 → 0.688 but not enough |
| is it the trimmers or Agent A's alignment? | **the trimmers** — trimming the *true* simulated MSA is worse (bmge −0.1245 vs −0.0662) and halves the oracle headroom (+0.0144 vs +0.0288) |
| what if the threshold could actually fire? | a recalibrated, out-of-fold-calibrated rule trims **14 %** of the test rows and still loses (Δrec **−0.0073**) → the conservative policy stays shipped |

So: **a new MSA has no generating tree → nothing can be labelled → the rule
answers `none` by design, not by accident.**

---

**Legend**

| shape | meaning |
|---|---|
| `([...])` | input / entry |
| `[[(...)]]` | process step |
| `{...}` | decision |
| `[(...)]` | stored artefact (knowledge base) |
| `-->` | main flow |
| `-.->` | feedback / context feed |

| colour | meaning |
|---|---|
| blue | runtime / tools |
| amber | decision logic |
| green | knowledge base |
| violet | ESM-2 subsystem |
