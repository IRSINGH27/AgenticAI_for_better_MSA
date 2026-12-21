"""Memory policy: a finished agent's model must not sit in RAM/VRAM.

The workstation has a 4 GB GPU and ollama keeps a model resident while it is
used.  Rules (from the sprint owner):

  * Agent A is finished  -> its model (llama3) must not be resident while
    Agent B works; unload it with `ollama stop llama3`.
  * Agent B's own model (qwen3.5:4b) is requested with keep_alive=0, so it is
    released right after each call and the GPU is free for ESM-2 in between.
  * Before a heavy GPU step (ESM column scoring) the LLM must be unloaded.
"""
import subprocess


def unload_model(model: str) -> str:
    """Unload an ollama model from memory (idempotent)."""
    try:
        r = subprocess.run(["ollama", "stop", model], capture_output=True,
                           text=True, timeout=120)
        return (r.stdout or r.stderr or "").strip() or f"rc={r.returncode}"
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {e}"


def loaded_models() -> list:
    """Models currently resident in ollama."""
    try:
        r = subprocess.run(["ollama", "ps"], capture_output=True, text=True,
                           timeout=60)
        lines = [l for l in (r.stdout or "").splitlines()[1:] if l.strip()]
        return [l.split()[0] for l in lines]
    except Exception:  # noqa: BLE001
        return []


def gpu_memory_mb() -> tuple:
    """(used, total) MiB of the first GPU, or (0, 0) if unavailable."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30)
        used, total = (r.stdout or "").strip().splitlines()[0].split(",")
        return int(used.strip()), int(total.strip())
    except Exception:  # noqa: BLE001
        return (0, 0)


def report() -> dict:
    return {"ollama_models": loaded_models(),
            "gpu_used_mb": gpu_memory_mb()[0],
            "gpu_total_mb": gpu_memory_mb()[1]}


def free_gpu_for_esm(model: str = "qwen3.5:4b") -> str:
    """Make sure no LLM holds the GPU before an ESM step."""
    msg = []
    for m in loaded_models():
        msg.append(f"{m}: {unload_model(m)}")
    if not msg:
        msg.append("no ollama model resident")
    return "; ".join(msg)
