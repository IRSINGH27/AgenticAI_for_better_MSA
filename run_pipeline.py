import sys
import os
import json
import shutil

# the entry point stays at the repo root; the code lives in src/agent_a/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import argparse
from agent_a.runtime.pipeline_loop import run_pipeline
from agent_a.align.tree_runner import infer_tree_to


def write_outputs(out_dir, alignment_text, fasta_text):
    """Write alignment, Agent B trimmed alignment, both trees, decision.json.

    Returns a dict of written paths. Tree/trim failures never raise — the
    pipeline result is already on disk by the time this runs.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = {}

    aln_path = os.path.join(out_dir, "alignment.afa")
    with open(aln_path, "w") as f:
        f.write(alignment_text)
    paths["alignment"] = aln_path

    # Agent B learned trimmer (column subset; `none` = identity)
    action, reason, trim_error = "none", "default", None
    trimmed = alignment_text
    try:
        repo_root = os.path.dirname(os.path.abspath(__file__))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from agent_b.scripts import decide as b_decide
        decision = b_decide.decide(
            alignment_text,
            fasta_text=fasta_text or "",
            use_llm=False,
            use_rag=True,
        )
        action = decision.get("action", "none")
        reason = decision.get("reason", "")
        trimmed = b_decide.apply_action(
            action, alignment_text, fasta_text or ""
        )
        if not trimmed:
            trimmed = alignment_text
            action, reason = "none", "trimmer returned empty -> none"
    except Exception as e:  # noqa: BLE001 — never fail a finished run
        trim_error = f"{type(e).__name__}: {e}"
        action, reason = "none", f"trim skipped ({trim_error})"
        trimmed = alignment_text

    trimmed_path = os.path.join(out_dir, "trimmed.afa")
    with open(trimmed_path, "w") as f:
        f.write(trimmed)
    paths["trimmed"] = trimmed_path

    # Tree from the final (untrimmed) alignment
    tree_path = os.path.join(out_dir, "tree.nwk")
    tree_ok = infer_tree_to(alignment_text, tree_path)
    if tree_ok:
        paths["tree"] = tree_path

    # Tree from the trimmed alignment (reuse when trimmer was a no-op)
    trimmed_tree_path = os.path.join(out_dir, "trimmed_tree.nwk")
    if trimmed == alignment_text and tree_ok:
        shutil.copyfile(tree_path, trimmed_tree_path)
        trimmed_tree_ok = True
    else:
        trimmed_tree_ok = infer_tree_to(trimmed, trimmed_tree_path)
    if trimmed_tree_ok:
        paths["trimmed_tree"] = trimmed_tree_path

    decision_rec = {
        "action": action,
        "reason": reason,
        "trim_error": trim_error,
        "tree_ok": tree_ok,
        "trimmed_tree_ok": trimmed_tree_ok,
        "files": {k: os.path.basename(v) for k, v in paths.items()},
    }
    decision_path = os.path.join(out_dir, "decision.json")
    with open(decision_path, "w") as f:
        json.dump(decision_rec, f, indent=2)
    paths["decision"] = decision_path
    return paths


def main():
    parser = argparse.ArgumentParser(description="Run MSA pipeline with AI control")
    parser.add_argument("fasta_file", nargs="?", help="Path to FASTA file")
    parser.add_argument("--max-iterations", "-n", type=int, default=10, help="Max iterations")
    parser.add_argument("--tolerance", "-t", type=float, default=0.001, help="Convergence tolerance")
    parser.add_argument("--patience", "-p", type=int, default=3, help="Convergence patience")
    parser.add_argument("--warm-start-threshold", "-w", type=float, default=0.8, help="Similarity threshold for warm start (0-1)")
    parser.add_argument("--esm-analysis", action="store_true", help="Run ESM probability analysis after alignment")
    parser.add_argument("--esm-refine-gaps", action="store_true", help="Use ESM conservation to refine gap placement")
    parser.add_argument("--esm-alpha", type=float, default=2.0, help="Gap penalty scaling factor for ESM-informed gaps")
    parser.add_argument(
        "--esm-post",
        choices=["always", "if_bad", "off"],
        default="if_bad",
        help="Post-align ESM refine: if_bad (default; only if gap still bad) | always | off",
    )
    parser.add_argument(
        "--policy",
        choices=["auto", "heuristic", "bali", "learned"],
        default="auto",
        help="Decision policy: auto (default; bali if learned policy exists) | heuristic | bali | learned (no LLM)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Write alignment.afa, trimmed.afa, tree.nwk, trimmed_tree.nwk, decision.json here",
    )
    args = parser.parse_args()

    if args.fasta_file:
        with open(args.fasta_file, "r") as f:
            fasta_text = f.read()
        print(f"Loaded: {args.fasta_file}")
    else:
        print("No FASTA file provided, using default example")
        fasta_text = None

    result = run_pipeline(
        fasta_text=fasta_text,
        max_iterations=args.max_iterations,
        convergence_tolerance=args.tolerance,
        convergence_patience=args.patience,
        warm_start_threshold=args.warm_start_threshold,
        esm_analysis=args.esm_analysis,
        esm_refine_gaps=args.esm_refine_gaps,
        esm_alpha=args.esm_alpha,
        esm_post=args.esm_post,
        policy=args.policy,
    )

    print("\n" + "=" * 40)
    print("FINAL RESULT:")
    print(f"  Iterations: {result['iterations']}")
    print(f"  Metrics: {result['final_metrics']}")
    print(f"  Experiment ID: {result['experiment_id']}")
    if result.get("esm_analysis"):
        print(f"  ESM Analysis: r={result['esm_analysis'].get('conservation_correlation', 'N/A')}")
    if result.get("esm_post_applied"):
        print(f"  ESM post: gap {result.get('esm_gap_before')} -> {result.get('esm_gap_after')}")
    print("\nAlignment preview:")
    print(result['final_alignment'][:500])

    if args.out_dir:
        paths = write_outputs(
            args.out_dir, result["final_alignment"], fasta_text or ""
        )
        print(f"\nOutputs written to {args.out_dir}:")
        for name, path in paths.items():
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
