#!/usr/bin/env python3
"""Agent B — the full workflow, staged and resumable.

    python agent_b/scripts/run_workflow.py --all
    python agent_b/scripts/run_workflow.py --stages labels,train,report

Stages
    fetch     download Open_Orthobench into agent_b/data/ (git-ignored)
    assemble  build trainingTrees/<family>/ from it (reference tree + sequences)
    validate  Phase 1: family count, tips, branch lengths, SHA256 -> report
    labels    generate the tree-based labels for the TRAIN+DEV families
    train     learn the threshold rule from the tree outcomes (train) and
              select the signal on dev
    labels-test   generate labels for the TEST families only (after the model
              is frozen — they are never used for fitting)
    evaluate  score the learned selection once on the test families
    report    the full statistical report

Every stage writes a marker into agent_b/results/workflow/, so an interrupted
run continues where it stopped.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from agent_b.scripts import config  # noqa: E402

PY = "/home/user/miniforge3/envs/seqTools/bin/python"
AI_PY = "/home/user/miniforge3/envs/AI/bin/python3"
MARK = config.AGENT_B_DIR / "results" / "workflow"
LOGS = config.AGENT_B_DIR / "results" / "workflow"


def marker(stage: str) -> pathlib.Path:
    return MARK / f"{stage}.done"


def done(stage: str) -> bool:
    return marker(stage).exists()


def log(stage: str, msg: str) -> None:
    MARK.mkdir(parents=True, exist_ok=True)
    with open(MARK / "workflow.log", "a") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')} [{stage}] {msg}\n")
    print(f"[{stage}] {msg}", flush=True)


def run(stage: str, cmd, env_extra=None) -> bool:
    """Run a stage as a subprocess; log to results/workflow/<stage>.log."""
    import os
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("MSA_ESM_DEVICE", "cpu")
    if env_extra:
        env.update(env_extra)
    out = LOGS / f"{stage}.log"
    log(stage, "-> " + " ".join(str(c) for c in cmd))
    with open(out, "w") as fh:
        rc = subprocess.run([str(c) for c in cmd], stdout=fh,
                            stderr=subprocess.STDOUT, env=env,
                            cwd=str(ROOT)).returncode
    if rc == 0:
        marker(stage).write_text(datetime.now().isoformat(timespec="seconds"))
        log(stage, "done")
        return True
    log(stage, f"FAILED rc={rc} (see {out})")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--replicates", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--length", type=int, default=300)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true",
                    help="re-run stages even if their marker exists")
    args = ap.parse_args()

    all_stages = ["fetch", "assemble", "validate", "labels", "train",
                  "labels-test", "evaluate", "report"]
    if args.all:
        stages = all_stages
    elif args.stages:
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    else:
        stages = all_stages

    if args.force:
        for s in stages:
            marker(s).unlink(missing_ok=True)

    t0 = time.time()
    for stage in stages:
        if done(stage) and not args.force:
            log(stage, "already done (skipping)")
            continue
        if stage == "fetch":
            script = ROOT / "logs_learn" / "fetch_orthobench.sh"
            if not script.exists():
                log(stage, "fetch script missing -> skipping (data already local?)")
                if (config.AGENT_B_DIR / "data" / "orthobench").exists():
                    marker(stage).write_text(datetime.now().isoformat(timespec="seconds"))
                    continue
                return 1
            if not run(stage, ["bash", str(script)]):
                return 1
        elif stage == "assemble":
            if not run(stage, [PY, HERE / "build_training_trees.py", "--all"]):
                return 1
        elif stage == "validate":
            if not run(stage, [PY, HERE / "phase1_validate.py"]):
                return 1
        elif stage == "labels":
            if not run(stage, [PY, HERE / "label_dataset.py",
                               "--replicates", args.replicates,
                               "--length", args.length,
                               "--threads", args.threads,
                               "--workers", args.workers,
                               "--splits", "train,dev"]):
                return 1
        elif stage == "train":
            if not run(stage, [PY, HERE / "train.py"]):
                return 1
        elif stage == "labels-test":
            if not run(stage, [PY, HERE / "label_dataset.py",
                               "--replicates", args.replicates,
                               "--length", args.length,
                               "--threads", args.threads,
                               "--workers", args.workers,
                               "--splits", "test"]):
                return 1
        elif stage == "evaluate":
            if not run(stage, [PY, HERE / "evaluate_selection.py"]):
                return 1
        elif stage == "report":
            if not run(stage, [PY, HERE / "report_phase6.py"]):
                return 1
    log("workflow", f"finished in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
