#!/usr/bin/env python3
"""SABRE: the pipeline tested on a dataset it never learned from.

SABRE (Edgar's compilation of SABMark v1.65) is registered **test-only**:
`benchmark/dataset_roles.py` refuses to split, sweep or learn from it, and
`agent_b/tests/test_split_leakage.py` keeps that true.  This harness only
*tests*: it aligns the cases, scores the alignments against the references
with `benchmark/sp_tc.py` (the same scorer the published qscore numbers were
cross-checked with) and writes the result.

**Nothing may leak into the learning path.**  Concretely:
  * the runs write to an ISOLATED knowledge base (`MSA_KNOWLEDGE_DIR`), so no
    SABRE experiment can ever be retrieved by another family's warm start or
    RAG context;
  * the shipped knowledge base's record count is asserted to be unchanged
    before and after the run;
  * the policy files are opened read-only - nothing is fitted here.

The arms (all on the same cases):
  mafft            mafft --auto, the default aligner
  muscle           muscle -align
  pipeline_learned the learned policy alone, no LLM (--policy learned)
  pipeline_llm     the decision engine, LLM included (--policy bali)

Usage:
    python benchmark/eval_sabre.py --workers 2
    python benchmark/eval_sabre.py --cases 10          # a quick subset
"""
import argparse
import json
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))

from dataset_roles import is_test_only  # noqa: E402
import sp_tc  # noqa: E402

BENCH = REPO / "src" / "benchmark" / "data" / "bench1.0" / "sabre"
RESULTS = REPO / "src" / "benchmark" / "results" / "results.jsonl"
KNOWLEDGE = REPO / "knowledge" / "experiments.jsonl.gz"
SEQUENCE_ENV = pathlib.Path("/home/user/miniforge3/envs/seqTools/bin")


def sabre_cases():
    """The cases the earlier cross-check used (from the recorded results)."""
    cases = []
    if RESULTS.exists():
        with RESULTS.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("dataset") == "sabre" and r.get("case"):
                    cases.append(r["case"])
    return sorted(set(cases))


def kb_experiment_count():
    """How many experiments the shipped knowledge base holds (gzip JSONL)."""
    import gzip
    if not KNOWLEDGE.exists():
        return 0
    n = 0
    with gzip.open(KNOWLEDGE, "rt") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def run_aligner(action: str, case: str) -> str:
    """Align one case with a plain aligner (no LLM).  -> the alignment text.

    The repo's own runners are used, so the baselines are produced by exactly
    the code path the earlier cross-check used.
    """
    inp = (BENCH / "in" / case).read_text()
    if action == "mafft":
        from agent_a.align.msa_runner import run_msa
        return run_msa(inp, {"strategy": "--auto"})
    from agent_a.align.muscle_runner import run_muscle
    return run_muscle(inp, {"strategy": "align"})


def run_pipeline(case: str, policy: str, kb_dir: str, out_dir: pathlib.Path):
    """Run the runtime on one case (a child process, its own group)."""
    cmd = [sys.executable, str(REPO / "run_pipeline.py"),
           str(BENCH / "in" / case), "--policy", policy,
           "--out-dir", str(out_dir)]
    env = dict(os.environ)
    # the ISOLATED knowledge base: no SABRE experiment is ever stored in the
    # shipped one (and so no other family's warm start can retrieve one)
    env["MSA_KNOWLEDGE_DIR"] = kb_dir
    # ... but the POLICIES live in the same directory, so they are pointed at
    # the shipped files explicitly (read-only): the policy is what the test
    # measures, and it must be the real one
    env["MSA_BALI_POLICY"] = str(REPO / "knowledge" / "bali_policy.json")
    env["AGENTB_POLICY"] = str(REPO / "knowledge" / "sim_trim_policy.json")
    env["MSA_ESM_DEVICE"] = "cpu"
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                              env=env)
        rc, out = proc.returncode, proc.stdout + proc.stderr
    except subprocess.TimeoutExpired:
        rc, out = -9, "timeout"
    wall = round(time.time() - t0, 1)
    aln = ""
    afa = out_dir / "alignment.afa"
    if afa.exists():
        aln = afa.read_text()
    return rc, aln, wall, out


def score_case(aln_text: str, case: str):
    if not aln_text.strip():
        return None
    ref = (BENCH / "ref" / case).read_text()
    try:
        return sp_tc.score(aln_text, ref, mask_lowercase=True)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def run_arm(arm: str, cases, kb_dir, work_dir: pathlib.Path, workers: int,
            llm_workers: int = 1):
    """One arm over all the cases -> a list of per-case records."""
    rows = []

    def one(case):
        out_dir = work_dir / arm / case
        out_dir.mkdir(parents=True, exist_ok=True)
        if arm in ("mafft", "muscle"):
            aln = run_aligner(arm, case)
            rc, wall, log = 0, 0.0, ""
        else:
            policy = "learned" if arm == "pipeline_learned" else "bali"
            rc, aln, wall, log = run_pipeline(case, policy, kb_dir, out_dir)
        s = score_case(aln, case)
        row = {"case": case, "arm": arm, "rc": rc, "wall_s": wall,
               "sp": (s or {}).get("sp"), "tc": (s or {}).get("tc"),
               "n_ref_pairs": (s or {}).get("n_ref_pairs"),
               "error": (s or {}).get("error")}
        # the decision trail (the policy's opinion + the LLM's action)
        row["llm_fallbacks"] = (log or "").count("[llm-fallback]")
        row["llm_decisions"] = sum(1 for line in (log or "").splitlines()
                                   if line.strip().startswith("action:"))
        for line in (log or "").splitlines():
            if "[evidence]" in line:
                row["policy_opinion"] = line.split("would pick ")[-1].split(" ")[0]
            if line.strip().startswith("action:"):
                row["last_action"] = line.split("action:")[1].split(",")[0].strip()
        # the tree artefact
        tree = out_dir / "tree.nwk"
        row["has_tree"] = tree.exists()
        return row

    # the LLM arm runs alone: two concurrent calls share the GPU split and
    # can exceed the client's timeout, which would drop the case into the
    # safe fallback (which TRIMS - and on SABRE that destroys the alignment)
    n_workers = llm_workers if arm == "pipeline_llm" else workers
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for i, row in enumerate(ex.map(one, cases), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(cases):
                print(f"  {arm}: {i}/{len(cases)}", flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=0,
                    help="only the first N cases (0 = all of them)")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel families for the non-LLM arms")
    ap.add_argument("--llm-workers", type=int, default=1,
                    help="parallel families for the LLM arm (1: concurrent "
                         "LLM calls starve each other on a 4 GB GPU)")
    ap.add_argument("--arms", default="mafft,muscle,pipeline_learned,pipeline_llm")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not is_test_only("sabre"):
        print("sabre is not registered as test-only — refusing to run",
              file=sys.stderr)
        return 1
    if not BENCH.exists():
        print(f"no SABRE data at {BENCH} (benchmark/download_data.sh)", file=sys.stderr)
        return 1

    cases = sabre_cases()
    if args.cases:
        cases = cases[:args.cases]
    print(f"SABRE (TEST-ONLY): {len(cases)} cases | arms {args.arms}")

    kb_before = kb_experiment_count()
    work = pathlib.Path(args.out) if args.out else pathlib.Path(
        tempfile.mkdtemp(prefix="sabre_eval_", dir="/tmp"))
    kb_dir = str(work / "kb")            # the ISOLATED knowledge base
    pathlib.Path(kb_dir).mkdir(parents=True, exist_ok=True)
    print(f"isolated knowledge base: {kb_dir}")
    print(f"the shipped knowledge base holds {kb_before} experiments (must not change)")

    t0 = time.time()
    all_rows = []
    for arm in args.arms.split(","):
        arm = arm.strip()
        if not arm:
            continue
        rows = run_arm(arm, cases, kb_dir, work, args.workers,
                       args.llm_workers)
        all_rows.extend(rows)
        sp = [r["sp"] for r in rows if r.get("sp") is not None]
        tc = [r["tc"] for r in rows if r.get("tc") is not None]
        wall = [r["wall_s"] for r in rows]
        print(f"  {arm:16s} n={len(sp)}  SP {statistics.mean(sp):.4f}  "
              f"TC {statistics.mean(tc):.4f}  {statistics.mean(wall):.1f} s/case")

    kb_after = kb_experiment_count()
    out_json = work / "sabre_results.jsonl"
    with out_json.open("w") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "dataset": "sabre",
        "test_only": True,
        "cases": len(cases),
        "arms": {},
        "kb_experiments_before": kb_before,
        "kb_experiments_after": kb_after,
        "kb_untouched": kb_before == kb_after,
        "results": str(out_json),
        "wall_s": round(time.time() - t0, 1),
    }
    for arm in {r["arm"] for r in all_rows}:
        rows = [r for r in all_rows if r["arm"] == arm]
        sp = [r["sp"] for r in rows if r.get("sp") is not None]
        tc = [r["tc"] for r in rows if r.get("tc") is not None]
        wall = [r["wall_s"] for r in rows]
        summary["arms"][arm] = {
            "n": len(sp), "sp": round(statistics.mean(sp), 4) if sp else None,
            "tc": round(statistics.mean(tc), 4) if tc else None,
            "sec_per_case": round(statistics.mean(wall), 1) if wall else None,
            "trees": sum(1 for r in rows if r.get("has_tree")),
            "errors": sum(1 for r in rows if r.get("error") or r.get("rc")),
            "actions": {a: sum(1 for r in rows if r.get("last_action") == a)
                        for a in {r.get("last_action") for r in rows if r.get("last_action")}},
            "llm_fallbacks": sum(r.get("llm_fallbacks", 0) for r in rows),
            "cases_with_llm_fallback": sum(1 for r in rows
                                           if r.get("llm_fallbacks")),
            "policy_agreement": sum(1 for r in rows if r.get("policy_opinion")
                                    and r.get("last_action") in (None, "accept")
                                    or (r.get("policy_opinion", "").startswith(r.get("last_action", "")))),
        }
    (work / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nresults -> {out_json}")
    if kb_before != kb_after:
        print("ERROR: the shipped knowledge base changed during a test-only run",
              file=sys.stderr)
        return 1
    print("the shipped knowledge base is untouched ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
