"""Shared validation of tool extra-args.

Both the LLM path (scripts/ai_controller.py) and the learned path
(scripts/learned_policy.py) must be able to request extra runner flags, and
both must be filtered by the same rules: only flags the chosen tool accepts,
never another tool's flags, and only gentle trim strategies.
"""
from typing import Iterable

from agent_a.core.mafft_config import MAFFT_COMMON_FLAGS, MAFFT_STRATEGIES
from agent_a.align.trimal_runner import TRIMAL_COMMON_FLAGS, TRIMAL_STRATEGIES

MUSCLE_ALLOWED = {
    "-perm", "-perturb", "-replicates", "-threads", "-quiet",
    "-diversified", "-stratified", "-maxcc",
    "-minconf", "-maxgapfract",
}

VALUE_FLAGS = {
    "--maxiterate", "--op", "--ep", "--bl", "--jt", "--thread",
    "-perm", "-perturb", "-replicates", "-threads", "-minconf", "-maxgapfract",
}


def _keep_flags(tokens: Iterable[str], allowed: set) -> str:
    tokens = list(tokens)
    kept = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        base = tok.split("=")[0]
        if base in allowed:
            kept.append(tok)
            if base in VALUE_FLAGS and "=" not in tok:
                if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                    kept.append(tokens[i + 1])
                    i += 2
                    continue
        i += 1
    return " ".join(kept)


def sanitize_extra_args(action: str, tool: str, extra_args: str) -> str:
    """Keep only flags the tool understands; drop everything else."""
    if not extra_args:
        return ""
    tokens = extra_args.split()

    if action == "trim":
        valid_first = set(TRIMAL_STRATEGIES.keys())
        valid_all = valid_first | set(TRIMAL_COMMON_FLAGS.keys())
        kept = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in valid_all:
                kept.append(tok)
                if tok not in valid_first and i + 1 < len(tokens) \
                        and not tokens[i + 1].startswith("-"):
                    kept.append(tokens[i + 1])
                    i += 2
                    continue
            i += 1
        if not kept or kept[0] not in valid_first:
            return ""
        return " ".join(kept)

    if tool == "muscle":
        allowed = set(MUSCLE_ALLOWED)
    elif tool == "mafft":
        allowed = set(MAFFT_COMMON_FLAGS.keys()) | set(MAFFT_STRATEGIES.keys())
        allowed |= {"--maxiterate", "--thread", "--quiet", "--reorder"}
    else:
        return ""

    return _keep_flags(tokens, allowed)


def split_selection(text: str):
    """Split a selection string into (tool, strategy, extra_args).

    "mafft:--auto|--op 2 --ep 0.123" -> ("mafft", "--auto", "--op 2 --ep 0.123")
    "muscle:super5"                  -> ("muscle", "super5", "")
    "mafft:--auto"                   -> ("mafft", "--auto", "")
    """
    tool, _, rest = (text or "").partition(":")
    strategy, _, extra = rest.partition("|")
    return tool.strip(), strategy.strip(), extra.strip()
