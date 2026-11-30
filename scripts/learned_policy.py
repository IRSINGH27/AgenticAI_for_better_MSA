"""Runtime side of the BAliBASE learned policy (P3/P5).

Loads knowledge/bali_policy.json (written by benchmark/learn_policy.py) and
exposes everything the pipeline needs at decision time — pure python, no
sklearn (trees are walked from their JSON form):

  load_policy()            -> dict | None   (cached; MSA_BALI_POLICY path override)
  walk_tree(tree, vec)     -> class label
  classify_sequence_type() -> ref11..ref50 | "unclassified"
  policy_thresholds()      -> runtime knobs (accept/switch/trim/esm)
  policy_start()           -> seeded start params from the class action table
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

from config import KNOWLEDGE_DIR
from feature_extract import FEATURE_KEYS, feature_vector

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


def policy_start(fasta_text: str, probe_metrics: Dict) -> Optional[Dict]:
    """Seed starting tool/strategy from the class action table.

    Returns current_params-style dict {tool, strategy} or None.
    """
    pred = predict_action(fasta_text, probe_metrics)
    best = class_action(classify_sequence_type(fasta_text, probe_metrics))
    chosen = pred or best
    if not chosen:
        return None
    action, strategy = chosen.get("action"), chosen.get("strategy") or ""
    if action in ("mafft", "muscle"):
        return {"tool": action, "strategy": strategy}
    if action == "esm2":
        return {"tool": "esm2", "strategy": "local"}
    return None


# ---------------------------------------------------------------- prompt block

def policy_block(sequence_type: Optional[str] = None,
                 probe_metrics: Optional[Dict] = None) -> str:
    """BALIBASE POLICY prompt section (policy='bali')."""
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
        f"gap_cut={th.get('gap_cut')} (above -> {th.get('high_gap_tool')}) "
        f"trim_gap>{th.get('trim_gap')} strategy={trim.get('strategy')}")
    if th.get("hill_cut") is not None:
        lines.append(
            f"hill_cut: {th.get('hill_metric')} > {th.get('hill_cut')} "
            f"-> {th.get('hill_tool')} (column diversity still high)")
    if esm.get("probe_band"):
        lines.append(f"esm probe band (delta-SP measured): gap in "
                     f"[{esm['probe_band'][0]}, {esm['probe_band'][1]}] -> try esm2")
    else:
        lines.append("esm probe: no band with measured SP gain yet — do NOT "
                      "switch to esm2 on gap alone")
    if esm.get("post_band"):
        lines.append(f"esm post band (delta-SP measured): gap in "
                     f"[{esm['post_band'][0]}, {esm['post_band'][1]}] -> run esm_post refine")
    else:
        lines.append("esm post: no band with measured SP gain — skip esm_post")
    lines.append("Precedence: BAliBASE policy > warm start > RAG > heuristics. "
                 "Trim stays gentle: -gappyout / -automated1 ONLY.")
    return "\n".join(lines)


# ------------------------------------------------------- policy="learned" mode

def policy_action(fasta_text: str, probe_metrics: Dict,
                  state: Optional[Dict] = None,
                  override: str = "thresholds") -> Dict:
    """Deterministic decision WITHOUT the LLM and WITHOUT any ground truth.

    Novel sequences have no reference, so no SP/TC exists at runtime — every
    input here is observable on the machine: gap/identity/conservation from
    the current alignment + input features. What the BAliBASE sweep supplied
    is the *mapping* (features -> what usually wins), stored in this policy.

    state: {"tool": current_tool, "iteration": n, "esm_tried": bool,
            "trim_tried": [..]}
    override: where learned predictions sit w.r.t. the dev-tuned thresholds
        "thresholds"  thresholds only — DEFAULT, chosen by benchmark/order_study
                      on dev (0.8785 vs learned 0.8642 / class 0.8707 /
                      agree 0.8768); the coordinate search tuned these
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
    gap = float(probe_metrics.get("gap_fraction") or 0)
    identity = float(probe_metrics.get("identity") or 0.5)
    seq_type = classify_sequence_type(fasta_text, probe_metrics)
    pred = predict_action(fasta_text, probe_metrics)

    # tree can also predict "trim" (best for this feature vector) — hold it aside
    preferred_trim = None
    if pred and pred.get("action") == "trim":
        preferred_trim = pred.get("strategy")

    # 1. thresholds (learned by coordinate search) — most conservative layer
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
    tree_pick = (pred if pred and pred.get("action") in ("mafft", "muscle", "esm2")
                 else None)
    cls = class_action(seq_type) if seq_type else None
    if cls and cls.get("action") not in ("mafft", "muscle", "esm2"):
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
    # override == "thresholds": pick stays None
    if pick:
        want = f"{pick['action']}:{pick['strategy']}"
    if override not in ("learned", "tree"):
        preferred_trim = None

    # 3. ESM probe only inside the band where it measured SP gain
    if tool != "esm2" and state.get("esm_tried") is False:
        band = (policy.get("esm") or {}).get("probe_band")
        if band and band[0] <= gap <= band[1]:
            return {"action": "change_tool", "tool": "esm2", "msa_mode": "local",
                    "extra_args": "",
                    "reason": f"policy: esm band {band} covers gap={gap:.3f}",
                    "confidence": "medium"}

    # 4. switch whenever tool OR strategy differs (deterministic -> no ping-pong)
    w_tool, _, w_strategy = want.partition(":")
    cur_strategy = str(state.get("strategy") or "")
    strategy_diff = bool(w_strategy) and bool(cur_strategy) \
        and w_strategy != cur_strategy
    if w_tool in ("mafft", "muscle", "esm2") and (w_tool != tool or strategy_diff):
        mode = {"mafft": "auto", "muscle": "align", "esm2": "local"}.get(w_tool, "auto")
        return {"action": "change_tool", "tool": w_tool, "msa_mode": mode,
                "strategy": w_strategy or mode,
                "reason": f"policy: want {want} (id={identity:.3f} gap={gap:.3f} "
                          f"type={seq_type})",
                "confidence": "high"}

    # 5. accept below the learned gap threshold (gap=0 is a perfect alignment)
    accept_gap = float(th.get("gap_cut", 0.15)) * 0.7
    if gap <= accept_gap:
        return {"action": "accept", "tool": tool, "msa_mode": "auto",
                "extra_args": "",
                "reason": f"policy: gap={gap:.3f} < accept {accept_gap:.3f}",
                "confidence": "high"}

    # 6. trim: tree-preferred first, else learned gap trigger (gentle only)
    strat = preferred_trim or (None if th.get("trim_gap") is None
                               else (policy.get("trim") or {}).get("strategy"))
    trim_gap = th.get("trim_gap")
    if strat and (preferred_trim or (trim_gap is not None and gap > float(trim_gap))):
        if strat not in state.get("trim_tried", []):
            return {"action": "trim", "tool": tool, "msa_mode": "auto",
                    "extra_args": strat,
                    "reason": (f"policy: trim {'(tree)' if preferred_trim else ''}"
                               f" gap={gap:.3f} trim_gap={trim_gap}"),
                    "confidence": "high"}

    return {"action": "refine", "tool": tool, "msa_mode": "auto",
            "extra_args": "",
            "reason": f"policy: refine (gap={gap:.3f}, id={identity:.3f}, "
                      f"type={seq_type})",
            "confidence": "medium"}
