"""Tool resolution for Agent B: binaries live in the seqTools conda env."""
import os
import shutil
import subprocess

from . import config


def run_tool(cmd, timeout: float = 600, env_extra: dict | None = None):
    """Run a binary from the tool env (seqTools) and return the result."""
    full = ["conda", "run", "-n", config.TOOL_ENV] + list(cmd)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(full, capture_output=True, text=True, timeout=timeout,
                          env=env)


def tool_version(cmd) -> str:
    try:
        r = run_tool(cmd, timeout=120)
        out = (r.stdout or "") + (r.stderr or "")
        for line in out.splitlines():
            if line.strip():
                return line.strip()
        return f"rc={r.returncode}"
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {e}"


def tool_help(cmd) -> str:
    try:
        r = run_tool(cmd + ["--help"], timeout=120)
        out = (r.stdout or "") + (r.stderr or "")
        return "\n".join(out.splitlines()[:40])
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {e}"


def which_tool(name: str) -> str | None:
    """Absolute path of a binary inside the tool env (None if absent)."""
    try:
        r = subprocess.run(["conda", "run", "-n", config.TOOL_ENV, "which", name],
                           capture_output=True, text=True, timeout=120)
        path = (r.stdout or "").strip().splitlines()
        return path[0] if path else None
    except Exception:  # noqa: BLE001
        return shutil.which(name)
