"""Runtime side of the BAliBASE learned policy (P3/P5).

Loads knowledge/bali_policy.json (written by benchmark/learn_policy.py) and
exposes everything the pipeline needs at decision time — pure python, no
sklearn (trees are walked from their JSON form):

  load_policy()            -> dict | None   (cached; MSA_BALI_POLICY path override)
  walk_tree(tree, vec)     -> class label
  classify_sequence_type() -> ref11..ref50 | "unclassified"
  policy_thresholds()      -> runtime knobs (accept/switch/trim/esm)
  policy_block()           -> prompt text: BALIBASE POLICY section
  policy_action()          -> full decision dict for policy="learned" (no LLM)

Paths: policy file lives next to the KB dir (config.KNOWLEDGE_DIR) so
MSA_KNOWLEDGE_DIR isolates it too; MSA_BALI_POLICY points elsewhere explicitly.
"""
import json
import os
import pathlib
import time
from typing import Dict, List, Optional

from agent_a.core.config import KNOWLEDGE_DIR
from agent_a.core.extra_args import split_selection
from agent_a.core.feature_extract import FEATURE_KEYS, feature_vector

_POLICY_CACHE: Optional[Dict] = None
_CACHE_TIME: float = 0.0


def policy_path() -> pathlib.Path:
    override = os.environ.get("MSA_BALI_POLICY")
    return pathlib.Path(override) if override else KNOWLEDGE_DIR / "bali_policy.json"


def load_policy(force: bool = False) -> Optional[Dict]:
    global _POLICY_CACHE, _CACHE_TIME
    path = policy_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    if not force and _POLICY_CACHE is not None and _CACHE_TIME >= mtime:
        return _POLICY_CACHE
    try:
        _POLICY_CACHE = json.loads(path.read_text())
        _CACHE_TIME = mtime
    except (OSError, json.JSONDecodeError):
        return None
    return _POLICY_CACHE


# ----------------------------------------------------------------- tree walk

def walk_tree(tree: Optional[Dict], vec: List) -> Optional[str]:
    """Walk an exported sklearn DecisionTree JSON. Missing features -> None."""
    if not tree or not vec:
        return None
    if any(v is None for v in vec):
        return None
    node = 0
    left = tree["children_left"]
    right = tree["children_right"]
    feats = tree["feature"]
    thr = tree["threshold"]
    while True:
        l, r = left[node], right[node]
        if l == -1 and r == -1:
            value = tree["value"][node]
            return tree["classes"][max(range(len(value)), key=value.__getitem__)]
        f = feats[node]
        if f < 0 or f >= len(vec):
            return None
        node = l if vec[f] <= thr[node] else r


def classify_sequence_type(fasta_text: str, probe_metrics: Dict) -> Optional[str]:
    policy = load_policy()
    if not policy or not policy.get("sequence_type_tree"):
        return None
    names = (policy.get("constraints") or {}).get("feature_names") or FEATURE_KEYS
    vec = feature_vector(fasta_text, probe_metrics, names)
    return walk_tree(policy["sequence_type_tree"], vec)


def predict_action(fasta_text: str, probe_metrics: Dict) -> Optional[Dict]:
    """Action tree prediction -> {action, strategy} or None."""
    policy = load_policy()
    if not policy or not policy.get("action_tree"):
        return None
    names = (policy.get("constraints") or {}).get("feature_names") or FEATURE_KEYS
    vec = feature_vector(fasta_text, probe_metrics, names)
    label = walk_tree(policy["action_tree"], vec)
    if not label or ":" not in label:
        return None
    action, strategy = label.split(":", 1)
    if "@" in strategy:                      # form "trim:-gappyout@mafft:--auto"
        strategy, base = strategy.split("@", 1)
        return {"action": action, "strategy": strategy, "base": base}
    return {"action": action, "strategy": strategy}


# --------------------------------------------------------------- policy views

def policy_thresholds() -> Dict:
    policy = load_policy() or {}
    return dict(policy.get("thresholds") or {})


def class_action(sequence_type: Optional[str]) -> Optional[Dict]:
    policy = load_policy() or {}
    table = policy.get("class_action_table") or {}
    if sequence_type and sequence_type in table:
        return table[sequence_type]["best_action"]
    # global fallback: the table's most frequent best action
    counts: Dict = {}
    for entry in table.values():
        key = json.dumps(entry["best_action"], sort_keys=True)
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return None
    return json.loads(max(counts, key=counts.get))


# ---------------------------------------------------------------- prompt block

def policy_block(sequence_type: Optional[str] = None,
                 probe_metrics: Optional[Dict] = None) -> str:
    """The learned policy as LLM context (bali mode).

    The LLM is asked for ONE selection (tool + parameters) — this agent does
    not refine.  The trim/ESM measurements are included because they belong
    to the trim/ESM agent, not because the LLM should act on them.
    """
    policy = load_policy()
    if not policy:
        return ""
    th = policy.get("thresholds") or {}
    expected = policy.get("expected") or {}
    esm = policy.get("esm") or {}
    trim = policy.get("trim") or {}
    best = class_action(sequence_type)
    lines = ["=== BALIBASE POLICY (supervised: SP/TC ground truth) ==="]
    lines.append(f"trained={policy.get('created')} dataset={policy.get('dataset')} "
                 f"n_train={policy.get('split', {}).get('n_train')} "
                 f"expected_SP={expected.get('dev_sp_mean')}")
    if sequence_type:
        lines.append(f"sequence_type (tree): {sequence_type}")
    if best:
        base = f" @ {best['base']}" if best.get("base") else ""
        lines.append(f"best action for this type: {best['action']}:{best['strategy']}"
                     f"{base} (expected SP~{best.get('best_sp_mean')})")
    lines.append(
        f"thresholds: default_tool={th.get('default_tool')} "
        f"id_cut={th.get('id_cut')} (below -> {th.get('low_id_tool')}) "
        f"gap_cut={th.get('gap_cut')} (above -> {th.get('high_gap_tool')})")
    if th.get("hill_cut") is not None:
        lines.append(
            f"hill_cut: {th.get('hill_metric')} > {th.get('hill_cut')} "
            f"-> {th.get('hill_tool')} (column diversity still high)")
    actions = policy.get("actions") or []
    if actions:
        lines.append("selectable actions (tool:parameters): "
                     + ", ".join(a if isinstance(a, str) else a.get("id", "")
                                 for a in actions))
    lines.append("YOUR JOB: pick ONE tool with the best parameters for these "
                 "sequences and stop — do NOT request a refine, do NOT trim "
                 "(a separate agent trims), do NOT switch tools repeatedly.")
    if esm.get("probe_band"):
        lines.append(f"esm probe band (delta-SP measured): gap in "
                     f"[{esm['probe_band'][0]}, {esm['probe_band'][1]}] "
                     f"(reference for the ESM agent)")
    if trim.get("strategy"):
        lines.append(f"trim reference for the trim agent: strategy="
                     f"{trim.get('strategy')} trigger_gap={trim.get('trigger_gap')}")
    lines.append("Precedence: BAliBASE policy > warm start > RAG > heuristics.")
    return "\n".join(lines)


# ------------------------------------------------------- policy="learned" mode

def policy_action(fasta_text: str, probe_metrics: Dict,
                  state: Optional[Dict] = None,
                  override: str = "thresholds") -> Dict:
    """Select the best tool + parameters for this input (aligner-chooser agent).

    Contract
    --------
    * The decision is a **selection**: {tool, strategy, extra_args}.  The agent
      picks the tool and its parameters from observables only (gap, identity,
      conservation, Hill numbers, input features) using the mapping learned
      from BAliBASE; SP/TC never enter a decision.
    * The agent selects **once**.  After the selection has been executed the
      caller sets ``state["selected"] = True`` and the policy accepts — there
      is no refine loop and no iteration over strategies.
    * Trimming and ESM are *not* this agent's business: they belong to the
      trim/ESM agent, whose training signal this policy still exports
      (``trim_candidates`` / ``esm`` blocks).  Any learned selection that
      points at ESM or a trim is ignored here.

    state: {"tool": current_tool, "strategy": current_strategy,
            "extra_args": current_extra_args, "selected": bool,
            "iteration": n, "esm_tried": bool, "trim_tried": [..]}
    override: where learned predictions sit w.r.t. the learned thresholds
        "thresholds"  thresholds only — DEFAULT (dev-tuned coordinate search)
        "learned"     tree/class table overrides thresholds
        "tree"        action tree only
        "class"       class action table only
        "agree"       tree and class table must agree to override
    """
    state = state or {}
    policy = load_policy()
    if not policy:
        return {"action": "accept", "tool": state.get("tool", "mafft"),
                "msa_mode": "auto", "extra_args": "",
                "reason": "no policy loaded", "confidence": "low"}
    th = policy.get("thresholds") or {}
    tool = state.get("tool", "mafft")
    cur_strategy = str(state.get("strategy") or "")
    cur_extra = str(state.get("extra_args") or "")
    gap = float(probe_metrics.get("gap_fraction") or 0)
    identity = float(probe_metrics.get("identity") or 0.5)
    seq_type = classify_sequence_type(fasta_text, probe_metrics)
    pred = predict_action(fasta_text, probe_metrics)

    def accept(reason: str, confidence: str = "high") -> Dict:
        # the contract is uniform: every decision names tool + parameters
        return {"action": "accept", "tool": tool, "msa_mode": "auto",
                "strategy": cur_strategy or ("align" if tool == "muscle"
                                             else "--auto"),
                "extra_args": cur_extra,
                "reason": reason, "confidence": confidence}

    # the agent selects once — after the selection ran, the answer is the
    # alignment we already have
    if state.get("selected"):
        return accept("policy: selection already executed", "high")

    # 1. learned thresholds (coordinate search on dev) — conservative layer
    want = th.get("default_tool", "mafft:--auto")
    if identity < float(th.get("id_cut", 0.30)):
        want = th.get("low_id_tool", want)
    if gap > float(th.get("gap_cut", 0.15)):
        want = th.get("high_gap_tool", want)
    hill_cut = th.get("hill_cut")
    if hill_cut is not None:
        hill = probe_metrics.get(th.get("hill_metric") or "hill_q1_avg")
        if hill is not None and float(hill) > float(hill_cut):
            want = th.get("hill_tool", want)

    # 2. learned prediction (tree / class table) — placement is override-mode
    tree_pick = (pred if pred and pred.get("action") in ("mafft", "muscle")
                 else None)
    cls = class_action(seq_type) if seq_type else None
    if cls and cls.get("action") not in ("mafft", "muscle"):
        cls = None
    pick = None
    if override == "tree":
        pick = tree_pick
    elif override == "class":
        pick = cls
    elif override == "learned":
        pick = tree_pick or cls
    elif override == "agree" and tree_pick and cls:
        if (f"{tree_pick['action']}:{tree_pick['strategy']}"
                == f"{cls['action']}:{cls['strategy']}"):
            pick = tree_pick
    if pick:
        want = f"{pick['action']}:{pick['strategy']}"

    # resolve the selection: this agent only aligns with MAFFT or MUSCLE
    w_tool, w_strategy, w_extra = split_selection(want)
    if w_tool not in ("mafft", "muscle"):
        w_tool, w_strategy, w_extra = tool, cur_strategy, cur_extra
    mode = {"mafft": "auto", "muscle": "align"}.get(w_tool, "auto")
    if not w_strategy:
        w_strategy = mode
    from agent_a.core.extra_args import sanitize_extra_args
    w_extra = sanitize_extra_args("change_tool", w_tool, w_extra)

    # 3. switch when tool, strategy or extra args differ
    strategy_diff = bool(w_strategy) and bool(cur_strategy) \
        and w_strategy != cur_strategy
    extra_diff = bool(w_extra) and w_extra != cur_extra
    if w_tool != tool or strategy_diff or extra_diff:
        return {"action": "change_tool", "tool": w_tool, "msa_mode": mode,
                "strategy": w_strategy, "extra_args": w_extra,
                "reason": f"policy: select {w_tool}:{w_strategy}"
                          + (f" {w_extra}" if w_extra else "")
                          + f" (id={identity:.3f} gap={gap:.3f} type={seq_type})",
                "confidence": "high"}

    # 4. accept below the learned gap threshold (gap=0 is a perfect alignment)
    accept_gap = float(th.get("gap_cut", 0.15)) * 0.7
    if gap <= accept_gap:
        return accept(f"policy: gap={gap:.3f} < accept {accept_gap:.3f}", "high")

    # 5. terminal: the selection is what we have — accept it
    return accept(f"policy: keep {tool}:{w_strategy} (id={identity:.3f} "
                  f"gap={gap:.3f} type={seq_type})", "medium")
