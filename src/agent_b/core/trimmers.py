"""Trimmer wrappers for Agent B.

Hard invariant for every trimmer: the output is a **column subset** of the
input alignment — same rows, same order, same names, same residue content per
row (only whole columns are dropped).  No realignment, no residue moves.
`agent_b/tests/test_column_subset.py` checks this for every trimmer.
"""
import os
import re
import pathlib
import tempfile

from agent_b.core import config
from agent_b.core import env
from agent_b.core.features import parse_alignment

TRIMAL_GAPPYOUT = "trimal_gappyout"
TRIMAL_AUTOMATED1 = "trimal_automated1"
BMGE_DEFAULT = "bmge_default"
ESM_TRIM = "esm_trim"


def _read(path) -> str:
    return pathlib.Path(path).read_text()


def _write_temp(text: str, suffix: str) -> str:
    fh = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False)
    fh.write(text)
    fh.close()
    return fh.name


def _trimal(alignment_text: str, strategy: str) -> str:
    """trimAl via the tool env; returns the trimmed alignment text."""
    src = _write_temp(alignment_text, ".afa")
    out = _write_temp("", ".afa")
    try:
        cmd = ["trimal", "-in", src, "-out", out, "-automated1" if strategy == "-automated1"
               else "-gappyout"]
        r = env.run_tool(cmd, timeout=300)
        if r.returncode != 0 or not os.path.exists(out):
            return ""
        return _read(out)
    finally:
        for p in (src, out):
            try:
                os.unlink(p)
            except OSError:
                pass


def trimal_gappyout(alignment_text: str) -> str:
    return _trimal(alignment_text, "-gappyout")


def trimal_automated1(alignment_text: str) -> str:
    return _trimal(alignment_text, "-automated1")


def _bmge_jar() -> str | None:
    """BMGE jar: the conda package ships it in <env>/share/bmge-*/BMGE.jar;
    a jar in agent_b/tools/ takes precedence.

    Lookup order: agent_b/tools/*.jar -> $CONDA_PREFIX/share/bmge-*/BMGE.jar ->
    the tool env's prefix (via `conda run ... printenv CONDA_PREFIX`).
    """
    import glob
    import os as _os
    import subprocess

    for p in sorted(config.TOOLS_DIR.glob("*.jar")):
        return str(p)

    prefixes = []
    if _os.environ.get("CONDA_PREFIX"):
        prefixes.append(_os.environ["CONDA_PREFIX"])
    try:
        r = subprocess.run(["conda", "run", "-n", config.TOOL_ENV,
                            "printenv", "CONDA_PREFIX"],
                           capture_output=True, text=True, timeout=60)
        if (r.stdout or "").strip():
            prefixes.append(r.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    for prefix in prefixes:
        hits = sorted(glob.glob(f"{prefix}/share/bmge-*/BMGE.jar"))
        if hits:
            return hits[0]
    return None


def bmge_default(alignment_text: str) -> str:
    """BMGE (Java) with its default options.

    Real CLI (BMGE 1.12): -i <infile> -t AA -of <outfile>  (fasta keeps the
    headers).  BMGE selects reliable blocks, i.e. it drops columns only.
    """
    jar = _bmge_jar()
    if not jar:
        return ""
    src = _write_temp(alignment_text, ".afa")
    out = _write_temp("", ".afa")
    try:
        cmd = ["java", "-jar", jar, "-i", src, "-t", "AA", "-of", out]
        r = env.run_tool(cmd, timeout=600)
        if r.returncode != 0:
            return ""
        return _read(out) if os.path.getsize(out) else ""
    finally:
        for p in (src, out):
            try:
                os.unlink(p)
            except OSError:
                pass


ESM_ACTION_RE = re.compile(r"^esm_trim_g(\d+)_q(\d+)$")


def esm_trim(alignment_text: str, fasta_text: str = "") -> str:
    """ESM column trimmer (Phase 5) — delegate to the ESM trimmer module."""
    from agent_b.runtime.esm_trimmer import trim_columns
    return trim_columns(alignment_text, fasta_text)


def esm_trim_params(action: str):
    """('esm_trim_g30_q10') -> (gap_threshold=0.30, importance_quantile=0.10)."""
    m = ESM_ACTION_RE.match(action or "")
    if not m:
        return None
    return (int(m.group(1)) / 100.0, int(m.group(2)) / 100.0)


TRIMMERS = {
    TRIMAL_GAPPYOUT: trimal_gappyout,
    TRIMAL_AUTOMATED1: trimal_automated1,
    BMGE_DEFAULT: bmge_default,
    ESM_TRIM: esm_trim,
}


def apply(action: str, alignment_text: str, fasta_text: str = "") -> str:
    """Apply a trimmer; falls back to the input alignment on failure.

    The column-subset invariant is enforced HERE as well as in the tests: a
    trimmer that returns anything other than a column subset (different rows,
    moved residues, extra columns) is rejected and the input is kept, so a
    misbehaving tool can never corrupt the alignment downstream.
    """
    fn = TRIMMERS.get(action)
    if fn is None:
        return alignment_text
    try:
        params = esm_trim_params(action)
        if params:                       # parameterised ESM variant
            from agent_b.runtime.esm_trimmer import trim_columns
            out = trim_columns(alignment_text, fasta_text,
                               gap_threshold=params[0],
                               importance_quantile=params[1])
        elif action == ESM_TRIM:
            out = fn(alignment_text, fasta_text)
        else:
            out = fn(alignment_text)
    except Exception:  # noqa: BLE001
        return alignment_text
    if not out:
        return alignment_text
    if not is_column_subset(alignment_text, out):
        print(f"  [trimmers] {action}: output is not a column subset -> rejected")
        return alignment_text
    return out


def is_column_subset(original: str, trimmed: str) -> bool:
    """True iff `trimmed` keeps the same rows and only drops columns."""
    h1, r1 = parse_alignment(original)
    h2, r2 = parse_alignment(trimmed)
    if h1 != h2 or len(r1) != len(r2):
        return False
    for orig, trimmed in zip(r1, r2):
        if len(trimmed) > len(orig):
            return False
        # the trimmed row must be a subsequence of the original row
        # (columns dropped, residues never moved)
        it = iter(orig)
        if not all(ch in it for ch in trimmed):
            return False
    return True
