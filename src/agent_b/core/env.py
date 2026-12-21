"""Tool resolution for Agent B: binaries live in the seqTools conda env."""
import os
import shutil
import sys
import subprocess

from agent_b.core import config


def _direct_path(cmd) -> str | None:
    """Absolute path of the binary when we ALREADY run inside the tool env.

    `conda run -n seqTools <cmd>` re-activates the environment for every
    single call (~1-2 s of CPU each).  When this script is executed by the
    tool env's own interpreter, the binary is right there: calling it
    directly is the same binary in the same environment, without the
    activation overhead (it matters: the proxy validation makes thousands of
    tool calls).
    """
    exe = str(cmd[0])
    prefix = sys.prefix                      # the env this interpreter lives in
    if not prefix.endswith(os.sep + "envs" + os.sep + config.TOOL_ENV):
        return None
    path = os.path.join(prefix, "bin", exe)
    return path if os.path.exists(path) else None


def run_tool(cmd, timeout: float = 600, env_extra: dict | None = None):
    """Run a binary from the tool env (seqTools) and return the result."""
    direct = _direct_path(cmd)
    full = ([direct] + list(cmd[1:])) if direct else \
        (["conda", "run", "-n", config.TOOL_ENV] + list(cmd))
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
