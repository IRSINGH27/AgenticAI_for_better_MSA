import re
import subprocess
import tempfile
import shutil
import os
from typing import Optional

from agent_a.core.config import CONDA_ENV


def run_msa(fasta_text: str, params: Optional[dict] = None) -> str:
    if params is None:
        params = {}

    strategy = params.get("strategy", "--auto")
    valid_strategies = {"--auto", "--localpair", "--globalpair", "--genafpair", "--retree", "--fast"}

    extra_args_str = params.get("extra_args", "")
    extra_args = extra_args_str.split() if extra_args_str else []

    # strategies that carry a value: "--retree 1", "--maxiterate 1000", ...
    # MAFFT needs them as two argv items; an unknown/unsupported strategy
    # silently became "--auto" before, which made the sweep's "--retree 1"
    # rows identical to "--auto" (a fake action in the training vocabulary)
    m = re.match(r"^(--[a-z]+)\s+(\S+)$", strategy or "")
    if m:
        flag, value = m.group(1), m.group(2)
        if flag in valid_strategies:
            strategy, extra_args = flag, [value] + extra_args
        else:
            strategy = "--auto"
    elif strategy not in valid_strategies:
        strategy = "--auto"

    if "--maxiterate" in extra_args:
        idx = extra_args.index("--maxiterate")
        if idx + 1 < len(extra_args) and not extra_args[idx + 1].startswith("-"):
            try:
                extra_args[idx + 1] = str(max(1000, int(extra_args[idx + 1])))
            except ValueError:
                extra_args[idx + 1] = "1000"
        else:
            extra_args = extra_args[:idx + 1] + ["1000"]

    try:
        check = subprocess.run(
            ["conda", "run", "-n", CONDA_ENV, "mafft", "--version"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if check.returncode != 0:
            raise RuntimeError("MAFFT not found in conda env")
    except FileNotFoundError:
        raise RuntimeError("Conda not found. Install conda or add mafft to PATH")

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "input.fasta")
        output_path = os.path.join(tmpdir, "output.fasta")

        with open(input_path, "w") as f:
            f.write(fasta_text)

        cmd = ["conda", "run", "-n", CONDA_ENV, "mafft", strategy] + extra_args + [input_path]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"MAFFT failed: {e.stderr.strip()}") from e

        return result.stdout