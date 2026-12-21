# Agent B — Phase 0 report (repo inspection, Agent A discovery, tool verification)

**Date:** 2026-12-01 · **Env:** `seqTools` · **Status:** complete

## 1. Agent A (frozen, read-only)

| item | location | notes |
|---|---|---|
| learned policy | `knowledge/bali_policy.json` | **Agent B must not read it** (import-boundary test) |
| decision layer | `src/agent_a/runtime/learned_policy.py`, `src/agent_a/runtime/pipeline_loop.py` | forbidden imports for Agent B |
| LLM client | `src/agent_a/llm/llm_core.py` (ollama, `llama3`) | Agent B has its own client/model |
| RAG store | `knowledge/*.toon.gz` + `tfidf_index.npz` | Agent B has its own store |
| aligner binaries | `seqTools` env (mafft 7.526, muscle 5.3, trimal) | shared, read-only |
| dataset roles | `src/benchmark/dataset_roles.py` | `TEST_ONLY_DATASETS = {"sabre"}` — Agent B reuses the convention |
| SP/TC scorer | `src/benchmark/sp_tc.py` | reference implementation (not needed by Agent B) |

Agent A's exported handoff for the trimmer (measured, not re-derived):
`knowledge/bali_policy.json` → `trim.candidates` (per base × strategy SP deltas)
and `esm` (band tables). Agent B may use these as a prior but learns its own.

## 2. Tools installed and verified (`seqTools`)

| tool | version | tiny test |
|---|---|---|
| mafft | 7.526 | align OK |
| muscle | 5.3 | (read-only for Agent B) |
| trimal (trimAl) | v1.5.rev1 | `-gappyout` OK |
| iqtree2 | **2.4.0** | `LG+G -fast -alrt 1000` → tree OK |
| bmge | 1.12 (jar in `<env>/share/bmge-1.12-1/BMGE.jar`) | trims 11→6 columns, column-subset OK |
| java | 11.0.27 | OK |
| dendropy | 5.1.3 | newick parse + bipartitions OK |
| scikit-learn | 1.9.1 | GBR fit OK |
| torch | 2.15.0+cu132 | CUDA OK (falls back to CPU) |
| transformers | 5.7.0 | ESM-2 loader shared with Agent A |
| pytest | 9.2.0 | OK |

Versions are recorded in `agent_b/results/tool_versions.txt` (regenerate with
`conda run -n seqTools python src/agent_b/evaluation/verify_tools.py`).

## 3. Flag findings (do not guess flags — the brief's rule paid off)

- **IQ-TREE refuses ultrafast bootstrap with `-fast`**: *"Ultrafast bootstrap does
  not work with -fast"*. So the fast search is used **without** `-B`; supports come
  from SH-aLRT (`-alrt 1000`). Split recovery is topology-only, which is what the
  scoring needs. Command (identical for every action):
  `iqtree2 -s aln.phy -m LG+G -fast -alrt 1000 -T <threads> -seed <seed> -pre <prefix>`
- **BMGE's real CLI** is `-i <infile> -t AA -of <outfile>`; `--version`/`--help`
  are rejected ("incorrect options"); without `-of` it writes no file.
- **IQ-TREE needs equal-length sequences** (a ragged test FASTA aborted it).
- **DendroPy 5** replaced `update_splits()/split_edges` with
  `update_bipartitions()/bipartition_encoding` (`Bipartition.leafset_taxa(ns)`);
  splits are stored canonically as the unordered pair {side, complement}.
- **BMGE's default output format is PHYLIP** → `-of` is required to keep headers.
- **AliSim needs the substitution model by NAME** for protein data: without
  `-m` it falls back to HKY and looks for a "HKY" file that neither the conda
  package nor the IQ-TREE release tarball ships ("ERROR: File not found HKY").
  `-m LG` (the protein model) works. The release tarball only contains
  `models.nex` (mixture models), not the `.dat` empirical models.
- **AliSim treats its output argument as a PREFIX** and appends the format
  extension ("sim" → "sim.fa"), so passing "sim.afa" yields "sim.afa.fa".

## 4. Memory policy (single workstation, 4 GB GPU)

- Agent A is finished → its `llama3` stays unloaded (`ollama stop llama3`).
- Agent B's LLM is `qwen3.5:4b` with `keep_alive: 0` → released after every call,
  so ESM-2 can use the GPU in between (`src/agent_b/runtime/memory.py`).
- `ollama ps` confirms idle models are released automatically.

## 5. IQ-TREE scoring design

- reference tree = the generating tree with internal branches collapsed when
  `length × alignment_length < 1`
- primary metric = fraction of reference splits recovered; also normalized RF
- noise floor = the same alignment re-run with ≥3 seeds; differences below the
  observed spread count as ties

## 6. Next

Phase 2 (skeleton + the three gating tests) is done — see `phase2_report.md`.
Phase 1 (tree-folder validation) waits for the tree folder; Phase 3 onwards
needs it.
