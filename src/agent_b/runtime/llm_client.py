"""Agent B's own LLM client (ollama, model qwen3.5:4b).

Deliberately separate from Agent A's src/agent_a/llm/llm_core.py: different model,
different JSON schema, different timeout, and `keep_alive: 0` so the model is
released from RAM/VRAM right after each call (the 4 GB GPU must stay free for
ESM-2 in between — see src/agent_b/runtime/memory.py).

The LLM contributes ONE feature ("would trimming this alignment help?"), never
the decision itself: the learned model plus a dev-tuned margin decide.
"""
import json
import re

import requests

from agent_b.core import config

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 180
DEFAULT_MODEL = "qwen3.5:4b"

SYSTEM = """You are a bioinformatics assistant judging one multiple sequence alignment.
You never see a reference alignment. Answer only whether trimming the alignment
(columns that are mostly gaps) is likely to IMPROVE the evolutionary tree that
would be inferred from it.

Answer with JSON only:
{"trim_helps": true | false, "confidence": 0.0 - 1.0, "reason": "<= 20 words"}"""


def ask(prompt: str, model: str = DEFAULT_MODEL, timeout: int = OLLAMA_TIMEOUT) -> dict:
    """One LLM call; the model is unloaded immediately afterwards."""
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "system": SYSTEM,
            "stream": False,
            "keep_alive": 0,          # release RAM/VRAM right after the call
            "options": {"num_predict": 200, "temperature": 0.0},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def ask_json(prompt: str, model: str = DEFAULT_MODEL) -> dict:
    """LLM call parsed into a dict (robust against stray prose)."""
    try:
        raw = ask(prompt, model=model).get("response", "")
    except Exception as e:  # noqa: BLE001
        return {"trim_helps": False, "confidence": 0.0,
                "error": f"{type(e).__name__}: {e}"}
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {"trim_helps": False, "confidence": 0.0, "error": "no json"}
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return {"trim_helps": False, "confidence": 0.0,
                "error": f"bad json: {e}"}
    out.setdefault("trim_helps", False)
    out.setdefault("confidence", 0.0)
    out.setdefault("reason", "")
    return out


def trim_opinion(feature_summary: str, model: str = DEFAULT_MODEL) -> dict:
    """The single LLM feature: does trimming look helpful?"""
    prompt = (f"Alignment summary (no reference available):\n{feature_summary}\n\n"
              "Would removing mostly-gap columns likely improve the inferred tree?")
    return ask_json(prompt, model=model)
