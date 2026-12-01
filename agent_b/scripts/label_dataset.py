#!/usr/bin/env python3
"""Phase 3/4 — generate Agent B's training labels from the tree pipeline.

For every family and replicate:
  1. simulate sequences on the family's scaled tree (AliSim) -> generated_seqs/
  2. let the frozen Agent A align them                       -> the input MSA
  3. apply every candidate trimming strategy                -> candidate MSAs
  4. infer a tree per candidate and score it against the scaled tree
  5. label better / similar / worse relative to the "none" baseline

Everything is tree-based: no BAliBASE alignment, no reference alignment, no
ground truth beyond the *generating* tree (used only for labelling).

Records are appended to Agent B's own RAG store
(agent_b/rag_store/trim_observations.jsonl) and can be re-used for training.
"""
import argparse
import json
import pathlib
import statistics
import sys
import time
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import (config, features as feat_mod, rag, simulate,  # noqa: E402
                              splits, tree_eval, trees)

# the 5 coarse actions (the catalogue the learner scores individually)
CANDIDATES = ["none", "trimal_gappyout", "trimal_automated1", "bmge_default",
               "esm_trim"]


def run_agent_a(seqs_path, out_path, policy: str = "learned") -> str:
    """Let the frozen Agent A align the simulated sequences.

    `--policy learned` is deterministic (no LLM) and still uses Agent A's
    BAliBASE-learned policy — the BAliBASE knowledge stays on Agent A's side;
    Agent B only sees the resulting alignment.
    """
    import subprocess
    here = pathlib.Path(__file__).resolve().parent.parent.parent
    cmd = ["conda", "run", "-n", config.AI_ENV,
           str(here / "benchmark" / "pipeline_case.py"),
           "--fasta", str(seqs_path), "--out", str(out_path),
           "--policy", policy]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not out_path.exists():
        return ""
    try:
        payload = json.loads(out_path.read_text())
    except (OSError, json.JSONDecodeError):
        return ""
    return payload.get("alignment") or ""


def build_records(family: str, replicate: int, scaled_newick: str,
                  threads: int = 8, epsilon: float = 0.002,
                  n_seeds: int = 3, length: int = 300,
                  indel_rate: float = 0.1, use_agent_a: bool = True) -> dict | None:
    """One record: every candidate's scores + the labels + the features."""
    fam = trees.ensure_skeleton(family)
    sim_path = fam / "generated_msa" / f"sim_{replicate}.afa"
    seqs_path = fam / "generated_seqs" / f"sim_{replicate}.fasta"
    # deterministic (fixed seed) -> reuse what a previous run produced
    if sim_path.exists() and seqs_path.exists():
        aln = sim_path.read_text()
    else:
        aln = simulate.simulate_alignment(scaled_newick, length=length,
                                          indel_rate=indel_rate,
                                          seed=config.SEED + replicate)
        if not aln:
            return None
        sim_path.write_text(aln)
        seqs_path.write_text(simulate.strip_gaps(aln))

    # the trimming input is AGENT A's alignment of the simulated sequences
    input_aln = aln
    agent_afa = fam / "generated_msa" / f"agentA_{replicate}.afa"
    if use_agent_a:
        if agent_afa.exists():                 # reuse the frozen Agent A run
            agent_aln = agent_afa.read_text()
        else:
            out_json = fam / "generated_msa" / f"agentA_{replicate}.json"
            agent_aln = run_agent_a(seqs_path, out_json)
            if agent_aln:
                agent_afa.write_text(agent_aln)
        if agent_aln:
            input_aln = agent_aln

    floor = tree_eval.noise_floor(input_aln, scaled_newick,
                                  seeds=tuple(range(1, n_seeds + 1)),
                                  threads=threads)
    scores = {}
    for cand in CANDIDATES:
        t0 = time.time()
        sc = tree_eval.score_action(input_aln, scaled_newick, cand,
                                    fasta_text=seqs_path.read_text(),
                                    threads=threads)
        sc["runtime_s"] = round(time.time() - t0, 2)
        scores[cand] = sc
    labels = tree_eval.label_candidates(scores, epsilon=epsilon, floor=floor)
    f = feat_mod.alignment_features(input_aln)
    rec = {
        "family": family,
        "replicate": replicate,
        "split": "train",              # split assignment is done by the trainer
        "features": {k: v for k, v in f.items() if isinstance(v, (int, float))},
        "noise_floor": floor,
        "results": [{"action": c, **{k: v for k, v in scores[c].items()},
                     **labels[c]} for c in CANDIDATES],
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default="", help="comma list (default: all)")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--length", type=int, default=300)
    ap.add_argument("--indel-rate", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epsilon", type=float, default=0.002)
    ap.add_argument("--split", default="auto",
                    choices=["auto", "train", "dev", "test"],
                    help="auto = family-level split (deterministic)")
    ap.add_argument("--no-agent-a", action="store_true",
                    help="trim the simulated MSA directly (skips Agent A)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fams = trees.load_families(require_tree=True)
    if args.families:
        wanted = {f.strip() for f in args.families.split(",")}
        fams = [f for f in fams if f["family"] in wanted]
    if not fams:
        print("no families with a tree under trainingTrees/ "
              "(see trainingTrees/README.md) — nothing to do")
        return 0

    split_of = splits.assign([f["family"] for f in fams])
    difficulty = {}
    print(f"families: {len(fams)} | replicates: {args.replicates} | "
          f"candidates: {len(CANDIDATES)}")
    print("family splits: " + ", ".join(
        f"{k}:{v}" for k, v in sorted(split_of.items())))
    n_written = 0
    for f in fams:
        fam = f["family"]
        # scale + subsample the family's tree once (the scaled tree is the
        # reference for every replicate of that family)
        try:
            import dendropy
            t = dendropy.Tree.get_from_string(f["newick"], schema="newick")
        except Exception as e:  # noqa: BLE001
            print(f"  {fam}: cannot parse tree ({e}) -> skipped")
            continue
        # the tree's OWN rates (no calibration): the pilot keeps the source
        # divergence, and the difficulty is recorded for the report
        scaled_newick = trees.to_newick(t)
        trees.write_reference_tree(fam, scaled_newick)
        difficulty[fam] = simulate.tree_difficulty(t)
        for rep in range(args.replicates):
            if args.dry_run:
                print(f"  {fam} rep{rep}: would simulate + score "
                      f"{len(CANDIDATES)} candidates")
                continue
            rec = build_records(fam, rep, scaled_newick,
                                threads=args.threads, epsilon=args.epsilon,
                                length=args.length, indel_rate=args.indel_rate,
                                use_agent_a=not args.no_agent_a)
            if rec is None:
                print(f"  {fam} rep{rep}: simulation failed -> skipped")
                continue
            rec["split"] = (split_of[fam] if args.split == "auto"
                             else args.split)
            rec["difficulty"] = difficulty.get(fam, {})
            rag.add_observation(rec)
            n_written += 1
            labs = [r["label"] for r in rec["results"]]
            print(f"  {fam} rep{rep}: " + ", ".join(
                f"{r['action']}={r['label']}" for r in rec["results"]))
    print(f"\nrecords written: {n_written} -> {rag.store_path()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
