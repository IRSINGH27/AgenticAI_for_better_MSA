#!/usr/bin/env python3
"""Run the FULL pipeline (LLM + learned policy -> MSA -> tree) on a test set.

Each family is a separate child process (its own process group) so a hung
tool or a runaway model can never take the batch down: the child is killed
after --timeout seconds and the family is recorded as a timeout.

Per family the run produces (under --out):
  alignment.afa      the MSA the pipeline settled on
  trimmed.afa        Agent B's trimmed MSA (a column subset, or a copy)
  tree.nwk           IQ-TREE tree from the untrimmed alignment
  trimmed_tree.nwk   IQ-TREE tree from the trimmed alignment
  decision.json      Agent B's action + reason + whether the trees are OK
and the stdout log (logs/<family>.log) with the LLM's decisions.

The knowledge base IS updated: every finished run is stored as an
experiment, so the next run's warm start and RAG context improve (that is
the self-supervised part of the pipeline).

Usage:
    python src/ops/run_pfam_testset.py --manifest data/pfam_test100/manifest.tsv
    python src/ops/run_pfam_testset.py --manifest ... --workers 2 --timeout 600
"""
import argparse
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUN_PIPELINE = REPO / "run_pipeline.py"

RE_ITER = re.compile(r"Iterations:\s*(\d+)")
RE_METRICS = re.compile(r"Metrics:\s*(\{.*\})")
RE_ESM = re.compile(r"ESM Analysis:\s*r=([-\d.eE]+)")
RE_ACTION = re.compile(r"action:\s*(\w+).*?reason:\s*(.*)$")
RE_TOOL = re.compile(r"action:\s*\w+,\s*.*?tool['\"]?[:=]\s*['\"]?(\w+)")


def parse_log(text: str) -> dict:
    """Pull the numbers we report out of the pipeline's stdout."""
    out = {}
    m = RE_ITER.search(text)
    if m:
        out["iterations"] = int(m.group(1))
    m = RE_METRICS.search(text)
    if m:
        try:
            out["final_metrics"] = json.loads(m.group(1).replace("'", '"'))
        except json.JSONDecodeError:
            pass
    m = RE_ESM.search(text)
    if m:
        try:
            out["esm_conservation_correlation"] = float(m.group(1))
        except ValueError:
            out["esm_conservation_correlation"] = m.group(1)
    # the last decision the engine printed (the one it acted on)
    actions = RE_ACTION.findall(text)
    if actions:
        out["decision_action"], out["decision_reason"] = actions[-1]
    tools = RE_TOOL.findall(text)
    if tools:
        out["tool"] = tools[-1]
    return out


def _kill_children():
    """Kill the process groups of the children still running.

    A child that outlives the runner keeps its CUDA context alive, and the
    GPU memory it holds starves the LLM (ollama offloads less to the GPU and
    the decode becomes an order of magnitude slower).
    """
    for pid in list(_CHILDREN):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    _CHILDREN.clear()


def _on_term(signum, frame):
    _kill_children()
    raise SystemExit(0)


_CHILDREN = set()


def run_one(job):
    family, case, out_dir, log_dir, timeout, esm_device, esm_threads, tree_threads = job
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(log_dir) / f"{family}.log"
    cmd = [sys.executable, str(RUN_PIPELINE), str(case),
           "--policy", "bali", "--esm-analysis",
           "--out-dir", str(out_dir)]
    env = dict(os.environ)
    env["MSA_ESM_DEVICE"] = esm_device
    if esm_threads:
        env["MSA_ESM_THREADS"] = str(esm_threads)
    env["MSA_TREE_THREADS"] = str(tree_threads)
    t0 = time.time()
    status, rc = "failed", None
    with open(log_path, "w") as fh:
        fh.write(f"# {' '.join(cmd)}\n\n")
        fh.flush()
        # start_new_session -> its own process group, so the whole tree of
        # child tools (mafft, iqtree2, the ESM pass) can be killed at once
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        child_pid = proc.pid
        _CHILDREN.add(child_pid)
        try:
            rc = proc.wait(timeout=timeout)
            status = "ok" if rc == 0 else "failed"
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(child_pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
            rc = -9
            status = "timeout"
        finally:
            _CHILDREN.discard(child_pid)
    wall = round(time.time() - t0, 1)
    info = parse_log(log_path.read_text(errors="replace"))
    info.update({"family": family, "status": status, "rc": rc,
                 "wall_s": wall,
                 "log": os.path.relpath(log_path.resolve(), REPO)})
    # Agent B's decision + the tree artefacts
    dec = out_dir / "decision.json"
    if dec.exists():
        try:
            d = json.loads(dec.read_text())
            info["agent_b_action"] = d.get("action")
            info["agent_b_reason"] = (d.get("reason") or "")[:200]
            info["tree_ok"] = d.get("tree_ok")
            info["trimmed_tree_ok"] = d.get("trimmed_tree_ok")
        except json.JSONDecodeError:
            pass
    for name in ("alignment.afa", "trimmed.afa", "tree.nwk", "trimmed_tree.nwk"):
        p = out_dir / name
        info[f"has_{name}"] = p.exists()
        if p.exists():
            info[f"bytes_{name}"] = p.stat().st_size
    if info.get("has_alignment.afa") and info.get("has_trimmed.afa"):
        a = (out_dir / "alignment.afa").read_text(errors="replace")
        b = (out_dir / "trimmed.afa").read_text(errors="replace")
        info["trim_changed_alignment"] = (a != b)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(REPO / "data" / "pfam_test100" / "manifest.tsv"))
    ap.add_argument("--cases-dir", default=str(REPO / "data" / "pfam_test100" / "cases"))
    ap.add_argument("--out", default=str(REPO / "data" / "pfam_test100_run"))
    ap.add_argument("--logs", default=str(REPO / "logs" / "pfam_testset"))
    ap.add_argument("--results", default=str(REPO / "data" / "pfam_test100_run" / "results.jsonl"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--esm-device", default="cpu",
                    help="MSA_ESM_DEVICE for the ESM-2 pass (cpu: the GPU is "
                         "shared with the LLM)")
    ap.add_argument("--esm-threads", type=int, default=4,
                    help="MSA_ESM_THREADS: cap the ESM pass so it leaves cores "
                         "for the LLM's CPU half (0 = no cap)")
    ap.add_argument("--tree-threads", type=int, default=4,
                    help="MSA_TREE_THREADS: IQ-TREE threads per family (the "
                         "same reason: the LLM needs the cores)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="comma list of families")
    ap.add_argument("--resume", action="store_true",
                    help="skip the families that already finished (ok) in the "
                         "results file")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    rows = []
    with open(args.manifest) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            if line.strip():
                rows.append(dict(zip(header, line.rstrip("\n").split("\t"))))
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        rows = [r for r in rows if r["family"] in wanted]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print("no families in the manifest", file=sys.stderr)
        return 1

    out_root = pathlib.Path(args.out)
    log_dir = pathlib.Path(args.logs)
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    results_path = pathlib.Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if args.resume and results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "ok":
                    done.add(row.get("family"))
        print(f"resume: {len(done)} families already done")

    jobs = [(r["family"], pathlib.Path(args.cases_dir) / f"{r['family']}.fasta",
             out_root / r["family"], log_dir, args.timeout, args.esm_device,
             args.esm_threads, args.tree_threads)
            for r in rows if r["family"] not in done]
    print(f"running {len(jobs)} families | workers {args.workers} | "
          f"timeout {args.timeout}s | esm device {args.esm_device}")
    print(f"logs -> {log_dir}\n")

    t0 = time.time()
    done = 0
    with open(results_path, "a") as out_fh:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for info in ex.map(run_one, jobs):
                done += 1
                out_fh.write(json.dumps(info) + "\n")
                out_fh.flush()
                m = info.get("final_metrics") or {}
                print(f"[{done}/{len(jobs)}] {info['family']} {info['status']:7s} "
                      f"{info['wall_s']:6.1f}s "
                      f"gap={m.get('gap_fraction')} id={m.get('identity')} "
                      f"tool={info.get('tool')} "
                      f"b_action={info.get('agent_b_action')} "
                      f"tree={info.get('tree_ok')}", flush=True)
    print(f"\ndone in {time.time()-t0:.0f}s -> {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
