# 05 — Runtime: the pipeline loop and the decision engine

## The entry point

```bash
python run_pipeline.py <family.fasta> --out-dir out/     # one family
python src/ops/run_pfam_testset.py --workers 2          # a whole test set
```

`run_pipeline.py` → `src/agent_a/runtime/pipeline_loop.py::run_pipeline` (the loop) →
`write_outputs` (the alignment, Agent B's trim, the trees, `decision.json`).

## The loop

```
for iteration in 1..max_iterations:
    probe  : align with the current tool          (MAFFT --auto first)
    measure: gap fraction, identity, conservation, Hill q0/q1/q2, length
    context: warm start + retrieved experiments + weighted recommendations + ESM hints
    decide : the policy decides (below)
    act    : change_tool | change_strategy | refine | accept | trim
    log    : one JSON line per step -> logs/<experiment_id>.jsonl
```

Convergence: `tolerance` (default **0.001**), `patience` (**3**), max
iterations **10**.  The CLI defaults now match the library defaults.

## The four policy modes (`--policy`)

| mode | who decides | notes |
|---|---|---|
| `auto` (default) | resolves to `bali` if `knowledge/bali_policy.json` loads, else `heuristic` | |
| `heuristic` | rule engine R1–R6 first, the LLM second, a safe fallback last | the **only** mode that may trim in-loop |
| `bali` | **the LLM decides**, with the learned knowledge and the RAG context injected | the LLM *proposes*; nothing overrides it |
| `learned` | the learned policy alone, no LLM call | fast and deterministic |

**The LLM's decision stands.**  The learned policy's decision is computed
alongside it and **logged as evidence** (`policy_agreement`, the policy's tool);
the agreement rate is a reported metric, not an override.

**The loop stops when a switch stops paying off.**  If a tool switch did not
reduce the gap fraction, the pipeline accepts the alignment it has instead of
letting the engine ask for another switch (measured: 4-10 iterations per family
before, 2-3 after — each iteration is an LLM call at 60-140 s on this box).
This is a *stopping* rule, not a quality claim about which alignment is better.

## What BAliBASE taught us

This block is **generated** from `knowledge/bali_policy.json` and the BAliBASE
sweep — it is the evidence the LLM reasons from, in place of a hardcoded rule
script.  Regenerate it after any refit:

```bash
python src/ops/gen_workspace_rules.py
```

<!-- BEGIN GENERATED: learned-knowledge -->
WHAT BALIBASE TAUGHT US  (310 cases: 233 train / 77 dev; SP against the reference alignment)

  aligner quality (mean SP over train+dev, higher is better):
    muscle:align                       0.8846
    muscle:super5                      0.8681
    mafft:--auto|--op 2 --ep 0.123     0.8672
    mafft:--auto                       0.8643
    mafft:--globalpair|--op 2 --ep 0.123 0.8563
    mafft:--globalpair                 0.8547
    mafft:--localpair|--op 2 --ep 0.123 0.8434
    mafft:--localpair                  0.8431
    mafft:--genafpair|--op 2 --ep 0.123 0.8288
    mafft:--genafpair                  0.8287
    mafft:--retree 1                   0.8070
    -> the best fixed aligner is muscle:align (+0.0165 over muscle:super5)

  per BAliBASE class (ref11 equidistant, ref12 non-homologous,
  ref20 similar, ref30 divergent, ref40 extreme, ref50 long):
    ref11  -> muscle:align           (margin over the runner-up 0.0400, n = 46)
    ref12  -> muscle:align           (margin over the runner-up 0.0031, n = 52)
    ref20  -> mafft:--auto           (margin over the runner-up 0.0032, n = 50)
    ref30  -> muscle:align           (margin over the runner-up 0.0103, n = 36)
    ref40  -> mafft:--globalpair     (margin over the runner-up 0.0004, n = 29)
    ref50  -> muscle:align           (margin over the runner-up 0.0017, n = 20)
    -> the right aligner depends on the family, and the class is
       predictable from the observables (the class tree below)

  when switching paid off (coordinate search on dev, SP optimised):
    identity < 0.45 -> muscle:align
    gap_fraction > 0.4 -> muscle:align
    otherwise -> mafft:--auto

  observables -> BAliBASE class (train accuracy 0.781):
    if nseqs <= 15.5 AND m_identity <= 0.256 AND m_conservation <= 0.0704 -> ref11 (p = 1.00)
    if nseqs <= 15.5 AND m_identity > 0.256 AND len_sd <= 95 AND len_spread <= 0.213 -> ref12 (p = 1.00)
    if nseqs > 15.5 AND m_conservation > 0.0959 AND m_identity <= 0.361 AND nseqs > 61 -> ref30 (p = 1.00)
    if nseqs > 15.5 AND m_conservation > 0.0959 AND m_identity > 0.361 AND seq_entropy_min <= 0.919 AND len_mean <= 325 -> ref20 (p = 1.00)
    if nseqs > 15.5 AND m_conservation > 0.0959 AND m_identity > 0.361 AND seq_entropy_min <= 0.919 AND len_mean > 325 -> ref20 (p = 0.90)
    if nseqs > 15.5 AND m_conservation <= 0.0959 AND len_cv > 0.377 AND seq_entropy_min > 0.9 -> ref40 (p = 0.85)
    if nseqs > 15.5 AND m_conservation > 0.0959 AND m_identity <= 0.361 AND nseqs <= 61 AND len_cv <= 0.0519 -> ref20 (p = 0.80)
    if nseqs <= 15.5 AND m_identity <= 0.256 AND m_conservation > 0.0704 -> ref11 (p = 0.70)
  observables -> the action directly (train accuracy 0.528 - WEAK evidence, barely better than chance):
    if nseqs <= 34.5 AND aa_entropy <= 0.958 AND len_spread <= 0.364 AND len_sd > 26.1 -> muscle:align (p = 1.00)
    if nseqs <= 34.5 AND aa_entropy > 0.958 AND seq_entropy_min > 0.932 AND len_spread > 0.213 -> muscle:align (p = 0.92)
    if nseqs > 34.5 AND aa_entropy <= 0.96 AND seq_entropy_min > 0.868 AND seq_entropy_mean <= 0.932 -> mafft:--auto (p = 0.85)
    if nseqs <= 34.5 AND aa_entropy <= 0.958 AND len_spread <= 0.364 AND len_sd <= 26.1 AND m_identity <= 0.223 -> muscle:align (p = 0.80)
    if nseqs <= 34.5 AND aa_entropy > 0.958 AND seq_entropy_min <= 0.932 AND len_min <= 184 -> mafft:--auto (p = 0.67)
    if nseqs <= 34.5 AND aa_entropy > 0.958 AND seq_entropy_min <= 0.932 AND len_min > 184 AND m_hill_q1_avg <= 3.2 -> mafft:--auto|--op 2 --ep 0.123 (p = 0.67)
    if nseqs <= 34.5 AND aa_entropy > 0.958 AND seq_entropy_min > 0.932 AND len_spread <= 0.213 -> muscle:align (p = 0.50)
    if nseqs > 34.5 AND aa_entropy > 0.96 AND seq_entropy_mean <= 0.95 -> muscle:align (p = 0.50)

  Decide from this evidence and from the metrics below. Where the
  evidence is silent for this family, use your own judgement.
<!-- END GENERATED: learned-knowledge -->

## The safety net

- the LLM's JSON is validated (`ai_controller._validate_action`): an unknown
  action falls back to `refine`, an unknown tool to `mafft`, the flags are
  sanitised per tool (`src/agent_a/core/extra_args.py`), and the metrics it echoes are
  checked against the real ones (a mismatch costs a retry, 3 attempts total)
- if the LLM fails entirely, the learned policy decides; if that fails too, the
  safe fallback (`accept` when the gap is small, `trim -gappyout` otherwise)
- a run never fails because of the LLM or of Agent B

## The ESM-2 pass

`--esm-analysis` (on by default in the Pfam runs) adds the ESM-2 conservation
analysis after the alignment; `--esm-post` decides whether the ESM pass may
also **re-place the gaps** (it is a no-op with the shipped policy: the learned
`post_band` is null).  See `06_tools` for the memory policy around it.
