#!/usr/bin/env python3
"""Phase 1 — validate the tree folder.

Reports, per family: tree file + SHA256, tip count, branch-length statistics
and (across families) whether the trees look like *independent* families.
The brief says to STOP AND ASK if there are fewer than about 10 independent
families — this script reports that condition and refuses to continue past it.

Writes agent_b/reports/phase1_trees.md.
"""
import argparse
import pathlib
import statistics
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import config, trees  # noqa: E402

MIN_FAMILIES = 10
MIN_TIPS = 10
MAX_TIPS = 200


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(config.REPORTS_DIR / "phase1_trees.md"))
    args = ap.parse_args()

    families = trees.load_families(require_tree=True)
    folders = trees.family_dirs()
    n_folders = len(folders)
    n_with_tree = len(families)

    # duplicate detection: same SHA256 = same tree twice
    by_sha = {}
    for f in families:
        if f["sha256"]:
            by_sha.setdefault(f["sha256"], []).append(f["family"])
    duplicates = {k: v for k, v in by_sha.items() if len(v) > 1}

    tip_counts = [f["n_tips"] for f in families if f["n_tips"]]
    usable = [t for t in tip_counts if MIN_TIPS <= t <= MAX_TIPS]
    too_small = [t for t in tip_counts if t < MIN_TIPS]
    too_large = [t for t in tip_counts if t > MAX_TIPS]

    lines = [
        "# Agent B — Phase 1 report (tree-folder validation)",
        "",
        f"**Date:** {datetime.now().isoformat(timespec='seconds')}  ",
        f"**Root:** `{trees.trees_root()}`  ",
        f"**Families with a tree:** {n_with_tree} (of {n_folders} folders)",
        "",
        "## Per family",
        "",
        "| family | tree file | sha256 (12) | tips | branch lengths n/min/max/mean |",
        "|---|---|---|---|---|",
    ]
    for f in families:
        bl = f["branch_lengths"]
        lines.append(
            f"| {f['family']} | `{pathlib.Path(f['tree_path']).name}` | "
            f"{(f['sha256'] or '')[:12]} | {f['n_tips']} | "
            f"{bl.get('n')} / {bl.get('min')} / {bl.get('max')} / {bl.get('mean')} |"
        )
    if not families:
        lines.append("| _(no trees found)_ | | | | |")

    lines += [
        "",
        "## Checks",
        "",
        f"- independent families: **{n_with_tree}** "
        f"(the brief says to stop and ask below ~{MIN_FAMILIES})",
        f"- families whose tree could not be parsed: "
        f"{sum(1 for f in families if f.get('error'))}",
        f"- duplicate trees (same sha256): {len(duplicates)}"
        + ("" if not duplicates else f" -> {list(duplicates.values())}"),
        f"- tip counts: min {min(tip_counts) if tip_counts else 0}, "
        f"median {statistics.median(tip_counts) if tip_counts else 0}, "
        f"max {max(tip_counts) if tip_counts else 0}",
        f"- families with a usable tip count ({MIN_TIPS}-{MAX_TIPS}): {len(usable)}"
        + (f"; too small: {too_small}" if too_small else "")
        + (f"; too large: {too_large}" if too_large else ""),
        "",
    ]

    blocking = []
    if n_with_tree < MIN_FAMILIES:
        blocking.append(
            f"only {n_with_tree} independent families with a tree — the brief "
            f"asks to stop and report when there are fewer than ~{MIN_FAMILIES}")
    if duplicates:
        blocking.append(f"{len(duplicates)} duplicate trees -> not independent")
    if any(f.get("error") for f in families):
        blocking.append("some trees failed to parse (see the table)")

    if blocking:
        lines += ["## STOP — needs the owner's answer", ""]
        lines += [f"- {b}" for b in blocking]
        lines += ["", "_No labels are generated until this is resolved._"]
    else:
        lines += ["## Status", "",
                  "Tree folder validated — Phase 3 (simulation + labels) can start."]

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")
    return 0 if not blocking else 2


if __name__ == "__main__":
    sys.exit(main())
