import math
import pathlib
import re
from typing import Dict, List, Optional, Tuple

import hashlib
import os

import torch
import torch.nn.functional as F
from transformers import EsmModel, EsmForMaskedLM, EsmTokenizer

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
MODEL_CACHE = SCRIPT_DIR.parents[1] / "models" / "models--facebook--esm2_t33_650M_UR50D"
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"

AA_TOKENS = list("ACDEFGHIKLMNPQRSTVWY")


def _resolve_model_path():
    snapshot_dir = MODEL_CACHE / "snapshots"
    if snapshot_dir.exists():
        snapshots = list(snapshot_dir.iterdir())
        if snapshots:
            return snapshots[0]
    return None


MODEL_DIR = _resolve_model_path()

_model = None
_tokenizer = None
_mlm_model = None

def _pick_device() -> str:
    """GPU if it really fits (ESM-2 fp32 needs ~2.6GB + activations), else CPU.

    A local LLM server (ollama) usually holds most of the GPU, so the free
    memory is checked instead of just torch.cuda.is_available().
    Override with MSA_ESM_DEVICE=cuda|cpu.
    """
    override = os.environ.get("MSA_ESM_DEVICE")
    if override:
        return override
    if torch.cuda.is_available():
        try:
            free, _total = torch.cuda.mem_get_info()
            if free > 3.2 * 1024 ** 3:
                return "cuda"
            print(f"  GPU busy ({free/1024**3:.1f} GB free) -> ESM on CPU")
        except Exception:  # noqa: BLE001
            pass
    return "cpu"


DEVICE = _pick_device()


def _load_model():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    if MODEL_DIR.exists():
        print("  Loading ESM-2 model from local cache...")
        _tokenizer = EsmTokenizer.from_pretrained(MODEL_DIR)
        _model = EsmModel.from_pretrained(MODEL_DIR)
    else:
        print("  Loading ESM-2 model (downloading ~1.2GB)...")
        _tokenizer = EsmTokenizer.from_pretrained(MODEL_NAME)
        _model = EsmModel.from_pretrained(MODEL_NAME)
    try:
        _model = _model.to(DEVICE)
    except torch.OutOfMemoryError:
        print("  ESM-2 model does not fit on the GPU -> CPU")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _model = _model.to("cpu")
    _model.eval()
    print(f"  ESM-2 model loaded on {_model.device}.")
    return _model, _tokenizer


def _load_mlm_model():
    global _mlm_model, _tokenizer
    if _mlm_model is not None:
        return _mlm_model, _tokenizer

    if _tokenizer is None:
        _load_model()

    if MODEL_DIR.exists():
        print("  Loading ESM-2 MLM head for probability computation...")
        _mlm_model = EsmForMaskedLM.from_pretrained(MODEL_DIR)
    else:
        print("  Loading ESM-2 MLM model...")
        _mlm_model = EsmForMaskedLM.from_pretrained(MODEL_NAME)
    # the MLM head runs on the CPU on purpose: it does not fit next to the
    # ESM-2 model in a 4 GB GPU, and it is only used by the ESM trimmer (once
    # per alignment, then cached)
    try:
        _mlm_model = _mlm_model.to(DEVICE)
    except torch.OutOfMemoryError:
        print("  ESM-2 MLM head does not fit on the GPU -> CPU")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _mlm_model = _mlm_model.to("cpu")
    _mlm_model.eval()
    print("  ESM-2 MLM model loaded.")
    return _mlm_model, _tokenizer


def _get_aa_token_ids(tokenizer) -> List[int]:
    return [tokenizer.convert_tokens_to_ids(aa) for aa in AA_TOKENS]


_PROB_CACHE: dict = {}


def _probabilities_on(model, tokenizer, entries, max_length, aa_token_ids, num_aa, max_entropy):
    """Forward pass for the MLM head (kept separate so it can be retried on CPU)."""
    all_probs = []
    with torch.no_grad():
        for entry in entries:
            seq_id, sequence = entry
            seq_len = len(sequence)
            if seq_len == 0:
                all_probs.append({"id": seq_id, "sequence": sequence,
                                  "p_true": [], "entropy": [], "conservation_score": []})
                continue
            chunks = [(st, sequence[st:st + max_length])
                      for st in range(0, seq_len, max_length)]
            full = torch.zeros(seq_len, num_aa)
            for start, chunk in chunks:
                inputs = tokenizer(chunk, return_tensors="pt", padding=False,
                                   truncation=True, max_length=max_length)
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                logits = model(**inputs).logits[0]
                for pos in range(logits.shape[0]):
                    p = torch.softmax(logits[pos], dim=-1)
                    if pos >= seq_len:
                        break
                    full[start + pos] = p[aa_token_ids]
            p_true = torch.zeros(seq_len)
            ent = torch.zeros(seq_len)
            cons = torch.zeros(seq_len)
            for i in range(seq_len):
                probs = full[i]
                total = float(probs.sum())
                p_true[i] = float(probs[max_entropy]) if total > 0 else 0.0
                nz = probs[probs > 0]
                ent[i] = float(-(nz * nz.log()).sum()) if nz.numel() else 0.0
                cons[i] = 1.0 - float(ent[i]) / max_entropy if max_entropy else 0.0
            all_probs.append({"id": seq_id, "sequence": sequence,
                              "p_true": p_true.tolist(),
                              "entropy": ent.tolist(),
                              "conservation_score": cons.tolist()})
    return all_probs


def _probabilities_pass(mlm_model, tokenizer, entries, max_length, aa_token_ids,
                        num_aa, max_entropy) -> List[Dict]:
    """One forward pass of the MLM head over the sequences."""
    all_probs = []
    with torch.no_grad():
        for seq_id, sequence in entries:
            seq_len = len(sequence)
            if seq_len == 0:
                all_probs.append({
                    "id": seq_id, "sequence": sequence,
                    "p_true": [], "entropy": [], "conservation_score": [],
                })
                continue

            chunks = []
            for start in range(0, seq_len, max_length):
                chunks.append((start, sequence[start:start + max_length]))

            full_p_true = torch.zeros(seq_len)
            full_entropy = torch.zeros(seq_len)
            full_conservation = torch.zeros(seq_len)

            for start, chunk in chunks:
                inputs = tokenizer(chunk, return_tensors="pt", padding=False,
                                   truncation=True, max_length=max_length)
                inputs = {k: v.to(mlm_model.device) for k, v in inputs.items()}
                outputs = mlm_model(**inputs)
                logits = outputs.logits[0, 1:-1, :]

                aa_logits = logits[:, aa_token_ids]
                aa_probs = F.softmax(aa_logits, dim=-1)

                chunk_len = min(len(chunk), seq_len - start)
                actual_tokens = tokenizer(chunk, return_tensors="pt")["input_ids"][0, 1:1 + chunk_len]

                for i in range(chunk_len):
                    token_id = actual_tokens[i].item()
                    try:
                        aa_idx = aa_token_ids.index(token_id)
                        p_true = aa_probs[i, aa_idx].item()
                    except ValueError:
                        p_true = 0.0
                    probs = aa_probs[i]
                    entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
                    conservation = (1.0 - (entropy / max_entropy)
                                    if max_entropy > 0 else 0.0)
                    full_p_true[start + i] = p_true
                    full_entropy[start + i] = entropy
                    full_conservation[start + i] = conservation

            all_probs.append({
                "id": seq_id,
                "sequence": sequence,
                "p_true": full_p_true.tolist(),
                "entropy": full_entropy.tolist(),
                "conservation_score": full_conservation.tolist(),
            })
    return all_probs


def compute_residue_probabilities(fasta_text: str, max_length: int = 1022) -> List[Dict]:
    """Per-residue probabilities from the ESM-2 MLM head.

    * cached by FASTA content: the ESM trimmer's threshold grid evaluates many
      candidates on the same alignment, and each call would otherwise reload
      the model and redo the forward pass
    * OOM-resilient: the ESM-2 model and the MLM head do not both fit in a
      4 GB GPU, so a CUDA OOM retries the pass on the CPU instead of failing
      (which used to be swallowed downstream and silently disabled the ESM
      trimmer)
    """
    key = (hashlib.sha1(fasta_text.encode()).hexdigest(), max_length)
    cached = _PROB_CACHE.get(key)
    if cached is not None:
        return cached
    mlm_model, tokenizer = _load_mlm_model()
    entries = _parse_fasta(fasta_text)
    aa_token_ids = _get_aa_token_ids(tokenizer)
    num_aa = len(aa_token_ids)
    max_entropy = math.log(num_aa)

    try:
        all_probs = _probabilities_pass(mlm_model, tokenizer, entries, max_length,
                                        aa_token_ids, num_aa, max_entropy)
    except torch.OutOfMemoryError:
        if str(mlm_model.device) == "cpu":
            raise
        print("  [esm] MLM head out of memory on GPU -> retrying on CPU")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mlm_model = mlm_model.to("cpu")
        all_probs = _probabilities_pass(mlm_model, tokenizer, entries, max_length,
                                        aa_token_ids, num_aa, max_entropy)

    if len(_PROB_CACHE) > 4:
        _PROB_CACHE.clear()
    _PROB_CACHE[key] = all_probs
    return all_probs


def _parse_fasta(fasta_text: str) -> List[Tuple[str, str]]:
    entries = []
    current_id = None
    current_seq = []
    for line in fasta_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None:
                entries.append((current_id, "".join(current_seq)))
            current_id = line[1:].split()[0]
            current_seq = []
        else:
            current_seq.append(line.upper())
    if current_id is not None:
        entries.append((current_id, "".join(current_seq)))
    return entries


_EMB_CACHE: dict = {}


def compute_residue_embeddings(fasta_text: str, max_length: int = 1022) -> List[Dict]:
    """Residue embeddings per sequence.

    Cached by FASTA content: the ESM post-refine runs once per base
    alignment, and the embeddings depend only on the input sequences — so the
    second base reused the first computation (that alone halved the ESM
    post time). One case is kept resident.
    """
    key = hashlib.sha1(fasta_text.encode()).hexdigest()
    cached = _EMB_CACHE.get(key)
    if cached is not None:
        return cached

    global DEVICE
    model, tokenizer = _load_model()
    entries = _parse_fasta(fasta_text)

    # tokenizer adds BOS/EOS: capacity is max_length-2 residues per chunk,
    # else truncation silently drops residues and the [start:end] copy hits a
    # shape mismatch (1022 vs 1020)
    capacity = max_length - 2
    hidden = model.config.hidden_size

    all_embeddings = []
    with torch.no_grad():
        for seq_id, sequence in entries:
            seq_len = len(sequence)
            if seq_len == 0:
                all_embeddings.append({"id": seq_id, "sequence": sequence,
                                       "embeddings": []})
                continue
            all_embeddings.append({
                "id": seq_id,
                "sequence": sequence,
                "embeddings": torch.zeros(seq_len, hidden),
            })

        # one padded forward pass per length-sorted batch instead of one per
        # sequence (and on the GPU) -> the ESM sweep gets ~5-10x faster
        chunks = []            # (seq_index, start, text)
        for si, (_seq_id, seq) in enumerate(entries):
            for start in range(0, len(seq), capacity):
                chunks.append((si, start, seq[start:start + capacity]))
        chunks.sort(key=lambda c: len(c[2]))

        i = 0
        while i < len(chunks):
            longest = len(chunks[i][2])
            # attention memory grows with len^2 -> keep long chunks in small
            # groups so the batch fits the GPU
            bs = max(1, min(8, 2048 // max(longest, 1)))
            group = chunks[i:i + bs]
            texts = [c[2] for c in group]
            side = getattr(tokenizer, "padding_side", "right")
            try:
                tokenizer.padding_side = "right"
                enc = tokenizer(texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=max_length)
            finally:
                tokenizer.padding_side = side
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            try:
                out = model(**enc)
            except torch.OutOfMemoryError:
                # the GPU filled up mid-run (another model took memory) ->
                # drop to CPU for the rest of the sweep
                DEVICE = "cpu"
                _model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                enc = {k: v.to("cpu") for k, v in enc.items()}
                out = model(**enc)
            hs = out.last_hidden_state
            for j, (si, start, text) in enumerate(group):
                take = min(len(text), hs.shape[1] - 2)
                if take <= 0:
                    continue
                emb = hs[j, 1:1 + take, :].to(all_embeddings[si]["embeddings"].device)
                all_embeddings[si]["embeddings"][start:start + take] = emb
            i += len(group)

    _EMB_CACHE.clear()
    _EMB_CACHE[key] = all_embeddings
    return all_embeddings


def compute_sequence_embedding(fasta_text: str) -> List[Dict]:
    residue_data = compute_residue_embeddings(fasta_text)
    results = []
    for entry in residue_data:
        if entry["embeddings"].numel() == 0:
            results.append({"id": entry["id"], "sequence": entry["sequence"], "embedding": None})
            continue
        mean_emb = entry["embeddings"].mean(dim=0)
        norm = torch.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        results.append({"id": entry["id"], "sequence": entry["sequence"], "embedding": mean_emb})
    return results


def cosine_similarity_matrix(embs1: torch.Tensor, embs2: torch.Tensor) -> torch.Tensor:
    norm1 = embs1 / (embs1.norm(dim=1, keepdim=True) + 1e-8)
    norm2 = embs2 / (embs2.norm(dim=1, keepdim=True) + 1e-8)
    return torch.mm(norm1, norm2.t())


def embedding_distance(seq1: str, seq2: str) -> float:
    fasta = f">seq1\n{seq1}\n>seq2\n{seq2}"
    seqs = compute_sequence_embedding(fasta)
    if seqs[0]["embedding"] is None or seqs[1]["embedding"] is None:
        return 0.0
    sim = torch.dot(seqs[0]["embedding"], seqs[1]["embedding"]).item()
    return float(max(0.0, sim))


def is_protein_sequence(fasta_text: str) -> bool:
    amino_acids = set("ACDEFGHIKLMNPQRSTVWYXBZJUO")
    entries = _parse_fasta(fasta_text)
    if not entries:
        return False
    for _, seq in entries:
        non_gap = set(seq.replace("-", "").replace(".", ""))
        if non_gap and len(non_gap & amino_acids) / len(non_gap) > 0.5:
            return True
    return False
