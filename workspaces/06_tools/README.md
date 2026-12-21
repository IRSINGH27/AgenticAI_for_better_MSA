# 06 — Tools: the external binaries and the memory policy

Every binary lives in the **`seqTools`** conda environment and is called
through `src/agent_b/core/env.py::run_tool`.  When the process already runs
inside that environment the binary is called directly (no `conda run`
activation overhead — it matters: the pipeline makes thousands of calls).

| tool | used for | command | notes |
|---|---|---|---|
| **MAFFT** | the default aligner | `mafft --auto`, `--localpair`, `--globalpair`, `--genafpair`, `--retree 1` (+ `--op/--ep` padding) | the probe is `--auto` |
| **MUSCLE** | the alternative aligner | `muscle -align`, `-super5` | wins on the BAliBASE regime (SP 0.8846 vs 0.8643) |
| **trimAl** | the trimmer | `trimal -gappyout`, `-automated1` | gentle only: `-strict/-strictplus/-nogaps` are banned (they delete indel columns) |
| **BMGE** | the trimmer | `java -jar BMGE.jar -i <aln> -t AA` | removes ~74 % of the columns |
| **IQ-TREE 2** | the tree | `iqtree2 -s <aln> -m LG+G -fast -alrt 1000 -T <n> -seed <s>` | `-fast` cannot be combined with ultrafast bootstrap, so the supports are SH-aLRT only |
| **ESM-2** | the conservation analysis | `esm2_t33_650M_UR50D` (cached in `models/`) | 2.5 GB on disk; the MLM head gives per-residue p_true and entropy |
| **ollama** | the LLM | `POST localhost:11434/api/generate` | `llama3` (8B, Q4_0); the Agent B client uses `qwen3.5:4b` |

## The memory policy (4 GB GPU)

The T600 has 4 GB of VRAM, which is not enough for the ESM-2 model *and* the
LLM at once — and `llama3` (8B, Q4_0, 5.6 GB) does not fit at all, so ollama
splits it **50/50 CPU/GPU**.  Consequences:

- the prefill of the ~3 k-token prompt costs **60-75 s on the CPU half** → the
  decision engine is the pipeline's bottleneck (not the aligners)
- `keep_alive: 0` releases the model right after a call (Agent B's client does
  this; the Agent A client keeps it for 5 minutes)
- the ESM-2 pass runs on the **CPU** (`MSA_ESM_DEVICE=cpu`) — 0.65 s/sequence
- `MSA_ESM_THREADS` / `MSA_TREE_THREADS` cap the heavy passes so the LLM keeps
  its cores; without the caps the LLM's call times out and the pipeline falls
  back to the learned policy
- `src/agent_b/runtime/memory.py::free_gpu_for_esm` unloads every resident ollama
  model before a heavy ESM step

## The environment

`envs/seqTools.yml` (the tools + scikit-learn 1.9.1 + torch 2.15) and
`envs/ai.yml` (the ESM stack).  `src/agent_a/core/config.py` and
`agent_b/src/agent_a/core/config.py` hold the paths and the env names.
