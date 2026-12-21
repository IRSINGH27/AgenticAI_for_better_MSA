import json
import os
import time

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
# The LLM call must not silently fall back to the learned policy: on this
# box llama3 is split 50/50 CPU/GPU (4 GB VRAM), so the prefill of a ~4k
# token prompt takes 10-60 s on the CPU half - and longer when the ESM pass
# is using the cores at the same time.
OLLAMA_TIMEOUT = 300


def ask_llm(prompt, model="llama3"):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        # num_ctx: the default 4096 is close to the real prompt size
        # (~3.6k tokens with the RAG context) -> give it headroom
        "options": {"num_predict": 200, "num_ctx": 8192}
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
    data = response.json()
    # MSA_LLM_DEBUG=<dir> dumps the prompt and ollama's own timings, so the
    # prompt size and the prefill rate can be checked instead of guessed
    dump_dir = os.environ.get("MSA_LLM_DEBUG")
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        stamp = time.strftime("%H%M%S") + f"_{os.getpid()}"
        with open(os.path.join(dump_dir, f"prompt_{stamp}.txt"), "w") as fh:
            fh.write(prompt)
        with open(os.path.join(dump_dir, f"timing_{stamp}.json"), "w") as fh:
            json.dump({"prompt_chars": len(prompt),
                       "prompt_eval_count": data.get("prompt_eval_count"),
                       "eval_count": data.get("eval_count"),
                       "total_duration_s": (data.get("total_duration") or 0) / 1e9,
                       "prompt_eval_duration_s": (data.get("prompt_eval_duration") or 0) / 1e9},
                      fh, indent=1)
    return data["response"]


def ask_llm_json(prompt, model="llama3"):
    system = """
You are an MSA alignment controller.

You MUST respond ONLY in valid JSON.

Required format:
{
  "action": "accept | refine | trim | change_tool | change_strategy | stop",
  "tool": "mafft | muscle | esm2",
  "msa_mode": "auto | localpair | globalpair | fast | align | progressive | super5 | local | global",
  "extra_args": "string of flags (empty if none)",
  "reason": "short explanation",
  "confidence": "low | medium | high",
  "metrics_echo": {
    "gap_fraction": <number you saw in prompt>,
    "sp_score": <number you saw in prompt>,
    "identity": <number you saw in prompt>
  }
}

RULES:
- NEVER accept if gap_fraction > 0.15
- If gap_fraction > 0.15 and current tool has been tried 2+ times, use action="change_tool" to switch tools
- You MUST echo the exact metric values you see in the prompt under metrics_echo
- Do NOT estimate or round metric values
"""

    full_prompt = system + "\n\nINPUT:\n" + prompt

    text = ask_llm(full_prompt, model)

    try:
        return json.loads(text)
    except:
        return {
            "error": "invalid_json",
            "raw_output": text
        }
