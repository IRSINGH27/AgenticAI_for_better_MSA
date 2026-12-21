#!/usr/bin/env python3
"""Score the learned selection ONCE on the held-out (test) families.

The test families were never used for fitting: the models and the thresholds
were learned on train, the signal was selected on dev, and the test labels are
generated only after that (workflow stage `labels-test`).

Reported: the trim rate, the tree-level difference against `none` with a
cluster bootstrap CI over families, the Wilcoxon test, and the effect size.
"""
import json
import pathlib
import statistics
import sys
from collections import defaultdict
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from agent_b.core import config
from agent_b.runtime import rag
from agent_b.core import stats
from agent_b.training.thresholds import thresholds as th  # noqa: E402
from agent_b.runtime.decide import decide as decide_mod  # noqa: E402


def main() -> int:
    policy = decide_mod.load_policy()
    model_info = policy.get("model") or {}
    rule = policy.get("threshold_rule") or {}
    if not model_info.get("path") or not rule.get("taus"):
        print("no trained model / threshold rule yet — run the train stage first")
        return 1

    import joblib
    blob = joblib.load(model_info["path"])
    models = blob.get("models") or {}
    signal = rule.get("signal") or "d_recovery"
    actions = rule.get("candidates") or []

    records = [r for r in rag.load_observations() if r.get("split") == "test"]
    if not records:
        print("no TEST records — run the labels-test stage first")
        return 1

    trows = th.tree_deltas(records)
    families = sorted({r["family"] for r in records})
    per_family = defaultdict(list)
    trimmed = total = 0
    calls = defaultdict(int)
    for r in trows:
        action, _margin = th.select(models, rule["taus"], r["features"], signal,
                                   actions, use_rag=bool(model_info.get("use_rag")))
        calls[action] += 1
        total += 1
        if action != "none":
            trimmed += 1
            per_family[r["family"]].append(r)

    diffs = {f: [x.get("d_recovery") or 0.0 for x in v]
             for f, v in per_family.items()}
    mean, lo, hi = stats.cluster_bootstrap_ci(diffs)
    flat = [d for v in diffs.values() for d in v]
    pval = stats.wilcoxon_signed_rank(flat)
    n_fam = len(families)

    # baseline: the same test families, candidate vs none (all candidates)
    base_diffs = {}
    for action, per in stats.family_differences(trows, "d_recovery").items():
        base_diffs[action] = list(per.values())

    if mean is not None:
        recovery_line = (f"**{mean:+.4f}** (95 % CI [{lo:+.4f}, {hi:+.4f}], "
                         f"cluster bootstrap over families)")
    else:
        recovery_line = ("**0.0000** — the learned rule selected `none` on "
                         "every test case (no trim ran, so the tree is unchanged)")

    lines = [
        "# Agent B — held-out evaluation (test families, scored once)",
        "",
        f"**Date:** {datetime.now().isoformat(timespec='seconds')}  ",
        f"**Test families:** {n_fam} ({', '.join(families)})  ",
        f"**Signal:** {signal} | **thresholds learned on:** train families "
        f"(signal selected on dev)",
        "",
        "## The learned selection vs `none`",
        "",
        f"- rows evaluated: {total} | **trimmed {trimmed} ({trimmed/total:.0%})**"
        if total else "- nothing evaluated",
        f"- families where a trim was chosen: {len(per_family)}/{n_fam}",
        f"- Δ split recovery: {recovery_line}",
        f"- Wilcoxon signed-rank p = {('%.4g' % pval) if pval is not None else '—'}"
        f" | rank-biserial {stats.rank_biserial(flat):+.3f} | "
        f"sign dominance {stats.sign_dominance(flat):+.3f}",
        f"- minimum detectable difference at 95 % power with {n_fam} families: "
        f"{stats.minimum_detectable_difference(statistics.stdev(flat) if len(flat)>1 else 0.0, n_fam) or 0.0}"
        + ("" if flat else " (no trimmed rows -> no spread)"),
        "",
        "## What the selection chose",
        "",
        "| action | times chosen |",
        "|---|---|",
    ]
    for action, n in sorted(calls.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{action}` | {n} |")

    lines += ["", "## Every candidate vs `none` on the same test families", "",
              "| action | Δ recovery | 95 % CI | Wilcoxon p |", "|---|---|---|---|"]
    for action, vals in sorted(base_diffs.items()):
        fam_vals = stats.family_differences(trows, "d_recovery")[action]
        m, l, h = stats.cluster_bootstrap_ci({f: [v] for f, v in fam_vals.items()})
        pv = stats.wilcoxon_signed_rank(list(fam_vals.values()))
        lines.append(f"| `{action}` | {m:+.4f} | [{l:+.4f}, {h:+.4f}] | "
                     f"{('%.4g' % pv) if pv is not None else '—'} |")

    lines += ["", "---", "",
              "The test families were not used for fitting: models and thresholds "
              "come from the train families, the signal was chosen on dev, and "
              "these labels were produced after the model was frozen.", ""]
    out = config.REPORTS_DIR / "phase6_test_evaluation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
