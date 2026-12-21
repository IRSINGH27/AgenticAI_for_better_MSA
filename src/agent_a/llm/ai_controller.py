import json
from typing import Any, Optional
from agent_a.llm.llm_core import ask_llm_json
from agent_a.core.mafft_config import MAFFT_STRATEGIES, MAFFT_COMMON_FLAGS
from agent_a.align.trimal_runner import TRIMAL_STRATEGIES, TRIMAL_COMMON_FLAGS
from agent_a.align.muscle_runner import MUSCLE_ALGORITHMS, MUSCLE_COMMON_FLAGS, MUSCLE_PERM_OPTIONS
from agent_a.align.esm_aligner import ESM_STRATEGIES, ESM_FLAGS
from shared.workspace import load_generated


def _build_prompt(metrics: dict, convergence: dict, extra_flags: dict) -> str:
    mafft_strategies = "\n".join([f"  {k}: {v}" for k, v in MAFFT_STRATEGIES.items()])
    mafft_flags = "\n".join([f"  {k}: {v}" for k, v in MAFFT_COMMON_FLAGS.items()])
    trimal_strategies = "\n".join([f"  {k}: {v}" for k, v in TRIMAL_STRATEGIES.items()])
    trimal_flags = "\n".join([f"  {k}: {v}" for k, v in TRIMAL_COMMON_FLAGS.items()])
    muscle_algorithms = "\n".join([f"  {k}: {v}" for k, v in MUSCLE_ALGORITHMS.items()])
    muscle_flags = "\n".join([f"  {k}: {v}" for k, v in MUSCLE_COMMON_FLAGS.items()])
    muscle_perm = "\n".join([f"  {k}: {v}" for k, v in MUSCLE_PERM_OPTIONS.items()])
    esm_strategies = "\n".join([f"  {k}: {v}" for k, v in ESM_STRATEGIES.items()])
    esm_flags = "\n".join([f"  {k}: {v}" for k, v in ESM_FLAGS.items()])

    hill_str = ""
    hill_q0 = metrics.get("hill_q0_avg", 0)
    hill_q1 = metrics.get("hill_q1_avg", 0)
    hill_q2 = metrics.get("hill_q2_avg", 0)
    hill_q1_max = metrics.get("hill_q1_max", 0)
    hill_problematic = metrics.get("hill_problematic_columns", [])
    if hill_q0 > 0:
        hill_str = f"""- hill_q0_avg: {hill_q0:.3f}  (avg distinct residues per column, 1=conserved, >5=very diverse)
- hill_q1_avg: {hill_q1:.3f}  (avg true diversity, 1=conserved, >10=very diverse)
- hill_q2_avg: {hill_q2:.3f}  (avg inverse Simpson, 1=conserved, >5=very diverse)
- hill_q1_max: {hill_q1_max:.3f}  (most diverse column)"""
        if hill_problematic:
            cols = ", ".join([f"col{c['column']}(d={c['hill_q1']:.1f},gap={c['gap_fraction']:.0%})" for c in hill_problematic[:5]])
            hill_str += f"\n- problematic columns: {cols}"

    extra_args_str = ""
    if extra_flags:
        extra_args_str = f"\nCurrent MAFFT extra args: {extra_flags.get('extra_args', '')}"
        if extra_flags.get('trimmed'):
            extra_args_str += f"\nAlignment was already trimmed with trimal"
        if extra_flags.get('current_tool'):
            extra_args_str += f"\nCurrent tool: {extra_flags.get('current_tool')}"

    rag_context = extra_flags.get("rag_context", "")

    # What BAliBASE taught us - generated from the fitted policy and the
    # BAliBASE sweep into workspaces/05_runtime/README.md.  This replaces the
    # old hardcoded rule script: the LLM now reasons from the measured
    # evidence instead of a reflex fitted to one regime.
    learned = load_generated("05_runtime", "learned-knowledge")
    if not learned:
        learned = ("(the learned evidence is not available - fall back to the "
                   "metrics alone and choose a sensible aligner)")

    # the probe (the first alignment) next to the current one, so the LLM can
    # see whether the switch it is considering was justified.  The gap is NOT a
    # quality score (on BAliBASE the SP-optimal alignment has a HIGHER gap),
    # so it is presented as evidence, not as a criterion.
    probe_line = ""
    probe = extra_flags.get("probe_metrics") or {}
    if probe.get("gap_fraction") is not None:
        probe_line = (f"\nThe first alignment (the mafft --auto probe) gave "
                      f"gap_fraction {probe['gap_fraction']:.4f}, "
                      f"identity {probe.get('identity', 0):.4f}. The current "
                      f"alignment gives gap_fraction "
                      f"{metrics.get('gap_fraction', 0):.4f}, identity "
                      f"{metrics.get('identity', 0):.4f}.")

    prompt = f"""You are an MSA (Multiple Sequence Alignment) controller with multiple alignment tools.

CURRENT ALIGNMENT METRICS:
- gap_fraction: {metrics.get('gap_fraction', 0):.4f}  (lower is better, ideal < 0.1)
- alignment_length: {metrics.get('alignment_length', 0)}
- avg_sequence_length: {metrics.get('avg_sequence_length', 0):.2f}
- sp_score: {metrics.get('sp_score', 0):.4f}  (Sum-of-Pairs, higher better, ideal > 0.5)
- cs_score: {metrics.get('cs_score', 0):.4f}  (Column Score, fraction conserved, ideal > 0.3)
- conservation: {metrics.get('conservation', 0):.4f}  (1-entropy, higher better)
- identity: {metrics.get('identity', 0):.4f}  (avg pairwise identity, higher better)
- gap_distribution: {metrics.get('gap_distribution', 0):.4f}  (gap clustering, lower=more even)
{hill_str}

CONVERGENCE STATUS:
- status: {convergence.get('status', 'unknown')}
- instability: {convergence.get('instability', 1.0):.4f}{extra_args_str}{probe_line}

{learned}

{rag_context}

AVAILABLE TOOLS:

1. MAFFT (alignment - most popular, accurate):
{mafft_strategies}
MAFFT FLAGS:
{mafft_flags}

2. MUSCLE (alignment - fast, good for diverse sequences):
{muscle_algorithms}
MUSCLE PERMUTATION OPTIONS (-perm):
{muscle_perm}
MUSCLE FLAGS:
{muscle_flags}

3. ESM-2 (alignment - deep learning embeddings, best for divergent proteins):
{esm_strategies}
ESM-2 FLAGS:
{esm_flags}

4. TRIMAL (trimming - removes poorly aligned columns):
{trimal_strategies}
TRIMAL FLAGS:
{trimal_flags}

HOW TO DECIDE:
- Decide from the evidence above (what BaliBASE measured) and from the current
  metrics. Where the evidence is silent for this family, use your own judgement.
- If the previous tool switch did not improve the metrics, do not switch again:
  accept the alignment you already have (a repeated switch only costs time).
- Trimming is a SEPARATE agent's job (Agent B trims the finished alignment):
  do not request a "trim" action.
- The gap fraction is NOT an alignment-quality score - a lower gap can mean a
  more compressed alignment that threw signal away. Judge the quality by the
  other metrics and by what the evidence says.

HARD CONSTRAINTS:
- NEVER pass MAFFT flags (--maxiterate, --op, --ep, --nuc, --amino) to muscle, and
  never pass muscle flags to mafft
- if you do use the trim action, extra_args must be "-gappyout" or "-automated1"
  only (NEVER -strict, -strictplus, or -nogaps - they remove indel/gap columns)

EXAMPLES:

Example 1 — a family the evidence says belongs to a MUSCLE class:
Metrics: gap_fraction=0.22, sp_score=0.25, identity=0.35, current_tool=mafft
Correct response:
{{"action": "change_tool", "tool": "muscle", "msa_mode": "align", "extra_args": "", "reason": "the learned evidence puts this family in a class where muscle:align wins", "confidence": "high", "metrics_echo": {{"gap_fraction": 0.22, "sp_score": 0.25, "identity": 0.35}}}}

Example 2 — a family the evidence says MAFFT handles:
Metrics: gap_fraction=0.05, sp_score=0.72, identity=0.65, current_tool=mafft
Correct response:
{{"action": "accept", "tool": "mafft", "msa_mode": "auto", "extra_args": "", "reason": "identity 0.65 is in the range where the evidence says mafft --auto wins, and the gap is already small", "confidence": "high", "metrics_echo": {{"gap_fraction": 0.05, "sp_score": 0.72, "identity": 0.65}}}}

OUTPUT JSON with keys:
- action: accept | refine | trim | change_tool | change_strategy | stop
- tool: mafft | muscle | esm2 (which tool to use)
- msa_mode: auto | localpair | globalpair | fast (for MAFFT) | align | progressive | super5 (for MUSCLE) | local | global (for ESM-2)
- extra_args: string of flags (depends on action)
- reason: short explanation
- confidence: high | medium | low
- metrics_echo: {{"gap_fraction": <value from prompt>, "sp_score": <value from prompt>, "identity": <value from prompt>}}
"""
    return prompt


def _build_retry_prompt(original_prompt: str, last_response: Any) -> str:
    return original_prompt + "\n\nPrevious response was invalid. Respond with ONLY valid JSON."


def _sanitize_extra_args(action: str, tool: str, extra_args: str) -> str:
    """Backwards-compatible wrapper around the shared sanitizer."""
    from agent_a.core.extra_args import sanitize_extra_args
    return sanitize_extra_args(action, tool, extra_args)


def _validate_action(response: Any) -> dict:
    if not isinstance(response, dict):
        raise ValueError("Response is not a dictionary")

    if response.get("error") == "invalid_json":
        raise json.JSONDecodeError(response.get("raw_output", ""), "", 0)

    allowed_actions = {"accept", "refine", "trim", "change_tool", "change_strategy", "stop"}
    allowed_tools = {"mafft", "muscle", "esm2"}
    allowed_modes = {"auto", "localpair", "globalpair", "fast", "align", "progressive", "super5", "local", "global"}
    allowed_confidence = {"high", "medium", "low"}

    action = response.get("action") or response.get("decision", "")
    tool = response.get("tool", "mafft")
    msa_mode = response.get("msa_mode", "auto")
    extra_args = response.get("extra_args", "")
    reason = response.get("reason", "")
    confidence = response.get("confidence", "medium")

    if not isinstance(action, str):
        action = "refine"
    elif action not in allowed_actions:
        action = "refine"

    if not isinstance(tool, str):
        tool = "mafft"
    elif tool not in allowed_tools:
        tool = "mafft"

    if not isinstance(msa_mode, str):
        msa_mode = "auto"
    elif msa_mode not in allowed_modes:
        msa_mode = "auto"

    if not isinstance(confidence, str):
        confidence = "medium"
    elif confidence not in allowed_confidence:
        confidence = "medium"

    if not isinstance(reason, str):
        reason = "No reason provided"
    if not isinstance(extra_args, str):
        extra_args = ""

    extra_args = _sanitize_extra_args(action, tool, extra_args)

    return {
        "action": action,
        "tool": tool,
        "msa_mode": msa_mode,
        "extra_args": extra_args,
        "reason": reason,
        "confidence": confidence,
        "metrics_echo": response.get("metrics_echo", {})
    }


def _check_metrics_echo(response: dict, actual_metrics: dict) -> bool:
    echo = response.get("metrics_echo")
    if not isinstance(echo, dict):
        return True

    for key in ("gap_fraction", "sp_score", "identity"):
        echoed = echo.get(key)
        actual = actual_metrics.get(key)
        if echoed is None or actual is None:
            continue
        try:
            if abs(float(echoed) - float(actual)) > 0.05:
                return False
        except (ValueError, TypeError):
            return False

    return True


def decide_action(metrics: dict, convergence: dict, extra_flags: Optional[dict] = None) -> dict:
    if extra_flags is None:
        extra_flags = {}

    prompt = _build_prompt(metrics, convergence, extra_flags)

    for attempt in range(3):
        try:
            result = ask_llm_json(prompt)
            validated = _validate_action(result)
            if not _check_metrics_echo(validated, metrics):
                if attempt == 2:
                    validated["reason"] = f"[metrics mismatch ignored after retries] {validated.get('reason', '')}"
                    validated["confidence"] = "low"
                else:
                    prompt = _build_retry_prompt(prompt, result)
                    continue
            return validated
        except (json.JSONDecodeError, ValueError) as e:
            if attempt == 2:
                raise ValueError(f"Failed to get valid LLM response after retries: {e}")
            prompt = _build_retry_prompt(prompt, result)

    raise ValueError("Unexpected error in LLM interaction")