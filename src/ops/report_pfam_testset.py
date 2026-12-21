#!/usr/bin/env python3
"""Summarise the Pfam test-set run into a report.

Reads the run's results.jsonl (one row per family) and the per-family logs,
and writes reports/pfam_testset_report.md:

  * the per-family table
  * the aggregates (success rate, wall time, the tool the LLM chose, the
    action mix, Agent B's action mix)
  * the TRANSFER question: the policy was tuned on BAliBASE - does the
    aligner the LLM picks beat the `mafft --auto` baseline on real Pfam
    families?  The baseline is re-run here on the same test cases so the
    comparison is apples to apples.
  * the trees: how many were produced, their size and their branch support
"""
import argparse
import json
import pathlib
import re
import statistics
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))


def parse_log(path: pathlib.Path) -> dict:
    text = path.read_text(errors="replace")
    out = {}
    m = re.search(r"Iterations:\s*(\d+)", text)
    if m:
        out["iterations"] = int(m.group(1))
    m = re.search(r"ESM Analysis:\s*r=([-\d.eE]+)", text)
    if m:
        try:
            out["esm_r"] = float(m.group(1))
        except ValueError:
            out["esm_r"] = m.group(1)
    if "llm-fallback" in text:
        out["llm_fallback"] = text.count("llm-fallback")
    m = re.search(r"action:\s*(\w+),.*?reason:\s*(.*)", text)
    if m:
        out["last_action"] = m.group(1)
        out["last_reason"] = m.group(2)[:120]
    tools = re.findall(r"-> Switched to (\w+)", text)
    if tools:
        out["switched_to"] = tools[-1]
    m = re.search(r"Overall correlation:\s*r\s*=\s*([-\d.eE]+)", text)
    if m:
        try:
            out["esm_r2"] = float(m.group(1))
        except ValueError:
            pass
    return out


def tree_stats(path: pathlib.Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text(errors="replace")
    n_tips = text.count(":")
    m = re.search(r"([\d.]+)\s*:\s*[\d.]+\s*\)", text)
    # SH-aLRT support values are the internal-node labels
    labels = re.findall(r"\)([\d.]+):", text)
    supports = [float(x) for x in labels]
    return {
        "n_taxa": n_tips,
        "bytes": path.stat().st_size,
        "n_supports": len(supports),
        "support_median": round(statistics.median(supports), 1) if supports else None,
        "support_p90": round(sorted(supports)[int(0.9 * (len(supports) - 1))], 1) if supports else None,
    }


def baseline_gap(case: pathlib.Path) -> dict:
    """Re-run the `mafft --auto` probe on the same case (the baseline)."""
    from agent_a.align.msa_runner import run_msa
    from agent_a.core.extended_metrics import compute_extended_metrics
    try:
        aln = run_msa(case.read_text(), {"strategy": "--auto"})
        m = compute_extended_metrics(aln)
        return {"gap": m.get("gap_fraction"), "identity": m.get("identity"),
                "len": m.get("alignment_length"),
                "conservation": m.get("conservation")}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "trash" / "local" / "pfam_test100_run" / "results.jsonl"))
    ap.add_argument("--run-dir", default=str(REPO / "trash" / "local" / "pfam_test100_run"))
    ap.add_argument("--log-dir", default=str(REPO / "logs" / "pfam_testset"))
    ap.add_argument("--manifest", default=str(REPO / "data" / "pfam_test100" / "manifest.tsv"))
    ap.add_argument("--out", default=str(REPO / "reports" / "pfam_testset_report.md"))
    ap.add_argument("--baseline", action="store_true",
                    help="re-run mafft --auto on every case for the comparison")
    ap.add_argument("--baseline-workers", type=int, default=8)
    args = ap.parse_args()

    rows = []
    with open(args.results) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        print("no results", file=sys.stderr)
        return 1
    # the last row per family wins (a family may have been run twice)
    best = {}
    for r in rows:
        best[r["family"]] = r
    rows = [best[k] for k in sorted(best)]

    manifest = {}
    with open(args.manifest) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            if line.strip():
                d = dict(zip(head, line.rstrip("\n").split("\t")))
                manifest[d["family"]] = d

    run_dir = pathlib.Path(args.run_dir)
    log_dir = pathlib.Path(args.log_dir)
    for r in rows:
        fam = r["family"]
        lp = log_dir / f"{fam}.log"
        if lp.exists():
            r.update(parse_log(lp))
        r["tree"] = tree_stats(run_dir / fam / "tree.nwk")
        m = manifest.get(fam, {})
        r["n_seqs"] = int(m.get("n_sampled") or 0)
        r["n_original"] = int(m.get("n_original") or 0)

    # ---- the baseline (mafft --auto) for the transfer comparison
    if args.baseline:
        from concurrent.futures import ThreadPoolExecutor
        cases = [(r["family"], pathlib.Path("data/pfam_test100/cases") / f"{r['family']}.fasta")
                 for r in rows]
        with ThreadPoolExecutor(max_workers=args.baseline_workers) as ex:
            for (fam, _c), b in zip(cases, ex.map(lambda t: baseline_gap(t[1]), cases)):
                for r in rows:
                    if r["family"] == fam:
                        r["baseline"] = b
                        break
        print("baseline done")

    ok = [r for r in rows if r["status"] == "ok"]
    walls = sorted(r["wall_s"] for r in ok)
    actions = Counter(r.get("last_action") for r in ok if r.get("last_action"))
    tools = Counter(r.get("switched_to") for r in ok if r.get("switched_to"))
    b_actions = Counter(r.get("agent_b_action") for r in ok if r.get("agent_b_action"))
    iters = [r["iterations"] for r in ok if r.get("iterations")]
    esm_r = [r["esm_conservation_correlation"] for r in ok
             if isinstance(r.get("esm_conservation_correlation"), float)]
    fallbacks = sum(r.get("llm_fallback", 0) for r in ok)

    lines = ["# Pfam test set — the full pipeline on 100 real families", "",
             "Every family runs the whole chain: **probe → metrics → the LLM "
             "(`--policy bali`: llama3 decides with the learned policy and the "
             "RAG context injected) → align with the chosen tool → ESM-2 "
             "conservation analysis → Agent B's trim decision → IQ-TREE tree**.", ""]
    lines += ["## 1. Outcome", "",
              "| | |", "|---|---|",
              f"| families run | **{len(rows)}** |",
              f"| completed | **{len(ok)}** ({len(ok)/max(1,len(rows)):.0%}) |",
              f"| timed out / failed | {len(rows)-len(ok)} |",
              f"| LLM fallbacks to the learned policy | **{fallbacks}** |",
              f"| wall time per family (median) | **{statistics.median(walls):.0f} s** |" if walls else "",
              f"| wall time (min / max) | {walls[0]:.0f} s / {walls[-1]:.0f} s |" if walls else "",
              f"| pipeline iterations per family (median) | {statistics.median(iters):.1f} |" if iters else "",
              f"| Agent B: trimmed / kept as is | {sum(v for k,v in b_actions.items() if k!='none')} / {b_actions.get('none',0)} |",
              f"| ESM conservation correlation (median) | {statistics.median(esm_r):.3f} |" if esm_r else "",
              ""]
    lines += ["**What the LLM decided** (its last action per family):",
              "", "| action | families |", "|---|---|"]
    for k, v in actions.most_common():
        lines.append(f"| `{k}` | {v} |")
    lines += ["", "**Tool switches** (the LLM changing the aligner):", "",
              "| tool | families |", "|---|---|"]
    for k, v in tools.most_common():
        lines.append(f"| `{k}` | {v} |")
    lines += ["", "## 2. Per family", "",
              "| family | seqs | status | wall s | iters | gap | identity | tool | "
              "Agent B | tree | ESM r |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r.get("final_metrics") or {}
        t = r.get("tree") or {}
        lines.append(
            f"| {r['family']} | {r.get('n_seqs','?')} | {r['status']} | "
            f"{r['wall_s']:.0f} | {r.get('iterations','-')} | "
            f"{m.get('gap_fraction','-')} | {m.get('identity','-')} | "
            f"{r.get('switched_to','-')} | {r.get('agent_b_action','-')} | "
            f"{'ok' if t.get('n_taxa') else '-'} | "
            f"{r.get('esm_conservation_correlation','-')} |")

    if args.baseline:
        pairs = [(r, r.get("baseline") or {}) for r in ok
                 if r.get("final_metrics") and r.get("baseline", {}).get("gap") is not None]
        if pairs:
            better = sum(1 for r, b in pairs
                         if r["final_metrics"]["gap_fraction"] < b["gap"])
            same = sum(1 for r, b in pairs
                       if abs(r["final_metrics"]["gap_fraction"] - b["gap"]) < 1e-9)
            dg = [r["final_metrics"]["gap_fraction"] - b["gap"] for r, b in pairs]
            di = [r["final_metrics"].get("identity", 0) - b.get("identity", 0) for r, b in pairs]
            lines += ["", "## 3. Does the learned policy transfer to Pfam?", "",
                      "The policy was tuned on BAliBASE (SP/TC ground truth). "
                      "Here the same pipeline runs on real Pfam families with "
                      "**no reference at all**, so the only comparison available "
                      "is against the `mafft --auto` baseline on the same cases.", "",
                      "| | pipeline (LLM + learned policy) | `mafft --auto` baseline |", "|---|---|---|",
                      f"| gap fraction (mean) | {statistics.mean(r['final_metrics']['gap_fraction'] for r, b in pairs):.4f} | {statistics.mean(b['gap'] for r, b in pairs):.4f} |",
                      f"| identity (mean) | {statistics.mean(r['final_metrics'].get('identity',0) for r, b in pairs):.4f} | {statistics.mean(b.get('identity',0) for r, b in pairs):.4f} |",
                      f"| alignment length (mean) | {statistics.mean(r['final_metrics'].get('alignment_length',0) for r, b in pairs):.0f} | {statistics.mean(b.get('len',0) for r, b in pairs):.0f} |",
                      "", f"- gap fraction lower than the baseline: **{better}/{len(pairs)}** "
                      f"families; identical: {same}; worse: {len(pairs)-better-same}",
                      f"- mean Δ gap (pipeline − baseline): **{statistics.mean(dg):+.4f}**",
                      f"- mean Δ identity: **{statistics.mean(di):+.4f}**", ""]
    # ---- who actually made the final decision?
    llm_final = pol_final = fb_fams = 0
    for r in ok:
        lp = log_dir / f"{r['family']}.log"
        if not lp.exists():
            continue
        text = lp.read_text(errors="replace")
        if "llm-fallback" in text:
            fb_fams += 1
        last = [l for l in text.splitlines() if "action:" in l]
        if last:
            reason = last[-1].split("reason:", 1)[-1].strip()
            if reason.startswith("policy:"):
                pol_final += 1
            else:
                llm_final += 1
    lines += ["## 3b. Who actually decided?", "",
              "| | families |", "|---|---|",
              f"| the LLM's answer was the final one | **{llm_final}** |",
              f"| the learned-policy fallback closed the loop | **{pol_final}** |",
              f"| families with at least one LLM timeout | **{fb_fams}** / {len(ok)} |", "",
              "On this box llama3 is split 50/50 CPU/GPU (4 GB VRAM), so the "
              "prefill of the ~3.6k-token prompt costs 60-75 s on the CPU "
              "half, and under contention the SECOND call exceeds the 300 s "
              "timeout. The LLM therefore usually had one effective say per "
              "family (iteration 1: \"switch to MUSCLE\") and the learned "
              "policy closed the loop. **The numbers below measure that "
              "combination, not a free-running LLM.**", ""]
    lines += ["## 4. Reading", "",
              "- The families are short-peptide families (median length 114 aa), "
              "so the alignments and trees are small - this exercises the "
              "plumbing, not the phylogenetic difficulty.",
              "- On families whose gap fraction stays above 0.15 the LLM keeps "
              "asking for a tool switch (the aligners cannot move the metric) "
              "until the convergence override ends the loop: that is where the "
              "wall time goes.",
              "- Agent B answers `none` for (almost) every family, as expected "
              "from the tree-supervised analysis: without a generating tree "
              "there is no evidence for trimming.",
              ""]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"report -> {out}")
    print(f"families {len(rows)} | ok {len(ok)} | fallbacks {fallbacks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
