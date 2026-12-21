import os
import shutil
import subprocess
import tempfile

from agent_a.core.config import CONDA_ENV

IQTREE_MODEL = "LG+G"


def infer_tree_to(alignment_text, out_nwk, seed=42, threads=8,
                  model=IQTREE_MODEL):
    # MSA_TREE_THREADS caps IQ-TREE: with several families in parallel the
    # default of 8 threads each starves the LLM's CPU half (llama3 is 50/50
    # CPU/GPU here), which makes its call hit the timeout.
    threads = int(os.environ.get("MSA_TREE_THREADS", threads))
    """Infer a phylogenetic tree with IQ-TREE 2 and write Newick to out_nwk.

    Returns True on success, False on failure (never raises for tool errors).
    Uses the same flags as src/agent_b/core/tree_eval.py:
      iqtree2 -s aln -m LG+G -fast -alrt 1000 -T <n> -seed <s> -pre <prefix>
    """
    if not alignment_text or not alignment_text.strip():
        return False
    out_nwk = os.path.abspath(out_nwk)
    os.makedirs(os.path.dirname(out_nwk) or ".", exist_ok=True)

    tmpdir = tempfile.mkdtemp(prefix="tree_runner_")
    try:
        src = os.path.join(tmpdir, "aln.fasta")
        with open(src, "w") as f:
            f.write(alignment_text)
        prefix = os.path.join(tmpdir, "run")
        cmd = [
            "conda", "run", "-n", CONDA_ENV, "iqtree2",
            "-s", src,
            "-m", model,
            "-fast",
            "-alrt", "1000",
            "-T", str(threads),
            "-seed", str(seed),
            "-pre", prefix,
        ]
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
        tree_file = prefix + ".treefile"
        if not os.path.exists(tree_file):
            return False
        shutil.copyfile(tree_file, out_nwk)
        return True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
