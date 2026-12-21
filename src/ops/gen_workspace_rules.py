#!/usr/bin/env python3
"""Generate the "What BAliBASE taught us" block for the runtime workspace.

The decision engine used to be handed a hardcoded rule script ("if
gap_fraction > 0.15 -> switch to MUSCLE"), which is a reflex fitted to one
regime and applied to all of them.  Instead the prompt now carries the
*evidence* the LLM reasons from, and this script produces that evidence from
the artefacts that were fitted on BAliBASE:

  knowledge/bali_policy.json      the thresholds, the per-class action table,
                                  the two decision trees (exported as JSON)
  benchmark/results/sweep.jsonl   the measured SP of every action (local,
                                  git-ignored -> the numbers are committed
                                  into the markdown, the runtime never
                                  needs the sweep)

The block is written into workspaces/05_runtime/README.md between the
BEGIN/END GENERATED markers, so the prompt and the documentation cannot drift
apart: both read the same text.

Usage:
    python src/ops/gen_workspace_rules.py
    python src/ops/gen_workspace_rules.py --check     # verify it is up to date
"""
import argparse
import json
import pathlib
import statistics
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))

from shared.workspace import load_generated, set_generated  # noqa: E402

WORKSPACE = "05_runtime"
BLOCK = "learned-knowledge"
POLICY = REPO / "knowledge" / "bali_policy.json"
SWEEP = REPO / "src" / "benchmark" / "results" / "sweep.jsonl"


# ------------------------------------------------------------------ the trees

def materialise_tree(tree: dict, max_leaves: int = 8):
    """A decision tree (exported as JSON) -> readable rules.

    The runtime walks the tree in pure Python; this is the same information
    in a form a language model can reason over: "if <feature> <= <t> and ...
    then <class> (p = ...)".
    """
    if not tree:
        return []
    features = tree.get("feature_names") or []
    classes = tree.get("classes") or []
    cl, cr = tree.get("children_left"), tree.get("children_right")
    feat, thr, val = tree.get("feature"), tree.get("threshold"), tree.get("value")
    if not cl:
        return []
    leaves = []

    def walk(i, cond):
        if cl[i] == -1:
            leaves.append((cond, val[i]))
            return
        name = features[feat[i]] if feat[i] < len(features) else f"f{feat[i]}"
        walk(cl[i], cond + [(name, "<=", thr[i])])
        walk(cr[i], cond + [(name, ">", thr[i])])

    walk(0, [])
    out = []
    for cond, dist in leaves:
        if not cond:
            continue
        best = max(range(len(dist)), key=lambda i: dist[i])
        out.append((cond, classes[best] if best < len(classes) else "?",
                    dist[best]))
    out.sort(key=lambda r: -r[2])
    return out[:max_leaves]


def render_tree(leaves, label_key: str) -> list:
    lines = []
    for cond, label, p in leaves:
        text = " AND ".join(f"{name} {op} {thr:.3g}" for name, op, thr in cond)
        lines.append(f"    if {text} -> {label} (p = {p:.2f})")
    return lines


# ------------------------------------------------------------------ the sweep

def action_quality():
    """{action: mean SP} over the sweep rows (train+dev cases).

    The sweep stores an action as (action, base, strategy); the policy's
    vocabulary spells the same thing "action:strategy[|base]" - e.g. the
    action `mafft` with base `mafft:--auto` and strategy `--op 2 --ep 0.123`
    is the policy's `mafft:--auto|--op 2 --ep 0.123`.
    """
    if not SWEEP.exists():
        return {}
    sp = defaultdict(list)
    with SWEEP.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("sp") is None or r.get("dataset") != "bali3":
                continue
            action = r.get("action") or ""
            base = r.get("base") or ""
            strategy = r.get("strategy") or ""
            key = f"{action}:{strategy}" if strategy else action
            if base:
                key = f"{key}|{base}"
            sp[key].append(r["sp"])
    return {k: statistics.mean(v) for k, v in sp.items() if len(v) >= 50}


# ------------------------------------------------------------------ the block

def build_block(policy: dict) -> str:
    th = policy.get("thresholds") or {}
    ct = policy.get("class_action_table") or {}
    quality = action_quality()
    lines = []
    lines.append("WHAT BALIBASE TAUGHT US  (310 cases: 233 train / 77 dev; "
                 "SP against the reference alignment)")
    lines.append("")

    if quality:
        # only the aligner vocabulary: trimming is Agent B's job and the
        # trim/esm_post rows are not aligner choices
        vocabulary = [a for a in (policy.get("actions") or []) if a in quality]
        lines.append("  aligner quality (mean SP over train+dev, higher is better):")
        for name in sorted(vocabulary, key=lambda a: -quality[a]):
            lines.append(f"    {name:34s} {quality[name]:.4f}")
        best = max(vocabulary, key=lambda a: quality[a])
        runner = sorted(vocabulary, key=lambda a: -quality[a])[1]
        lines.append(f"    -> the best fixed aligner is {best} "
                     f"(+{quality[best]-quality[runner]:.4f} over {runner})")
        lines.append("")

    if ct:
        lines.append("  per BAliBASE class (ref11 equidistant, ref12 non-homologous,")
        lines.append("  ref20 similar, ref30 divergent, ref40 extreme, ref50 long):")
        for cls in sorted(ct):
            e = ct[cls]
            act = e.get("best_action") or {}
            name = act.get("action", "?")
            strat = act.get("strategy") or ""
            label = f"{name}:{strat}" if strat else name
            lines.append(f"    {cls:6s} -> {label:22s} "
                         f"(margin over the runner-up "
                         f"{e.get('margin_over_2nd', 0):.4f}, "
                         f"n = {e.get('n_cases', 0)})")
        lines.append("    -> the right aligner depends on the family, and the class is")
        lines.append("       predictable from the observables (the class tree below)")
        lines.append("")

    lines.append("  when switching paid off (coordinate search on dev, SP optimised):")
    lines.append(f"    identity < {th.get('id_cut', 0.45)} -> "
                 f"{th.get('low_id_tool', 'muscle:align')}")
    lines.append(f"    gap_fraction > {th.get('gap_cut', 0.40)} -> "
                 f"{th.get('high_gap_tool', 'muscle:align')}")
    lines.append(f"    otherwise -> {th.get('default_tool', 'mafft:--auto')}")
    lines.append("")

    cls_tree = policy.get("sequence_type_tree") or {}
    act_tree = policy.get("action_tree") or {}
    if cls_tree:
        lines.append(f"  observables -> BAliBASE class "
                     f"(train accuracy {cls_tree.get('train_accuracy', 0):.3f}):")
        for line in render_tree(materialise_tree(cls_tree), "class"):
            lines.append(line)
    if act_tree:
        lines.append(f"  observables -> the action directly "
                     f"(train accuracy {act_tree.get('train_accuracy', 0):.3f} "
                     f"- WEAK evidence, barely better than chance):")
        for line in render_tree(materialise_tree(act_tree), "action"):
            lines.append(line)
    lines.append("")
    lines.append("  Decide from this evidence and from the metrics below. Where the")
    lines.append("  evidence is silent for this family, use your own judgement.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if the block is out of date")
    args = ap.parse_args()

    if not POLICY.exists():
        print(f"no policy at {POLICY}", file=sys.stderr)
        return 1
    policy = json.loads(POLICY.read_text())
    body = build_block(policy)
    current = load_generated(WORKSPACE, BLOCK)
    if args.check:
        if current.strip() != body.strip():
            print("the generated block is OUT OF DATE "
                  "(run src/ops/gen_workspace_rules.py)")
            return 1
        print("the generated block is up to date")
        return 0
    if not set_generated(WORKSPACE, BLOCK, body):
        print(f"no BEGIN/END GENERATED markers for '{BLOCK}' in "
              f"workspaces/{WORKSPACE}/README.md", file=sys.stderr)
        return 1
    print(f"wrote the learned-knowledge block "
          f"({len(body)} chars) into workspaces/{WORKSPACE}/README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
