import math
from typing import Dict, List, Optional, Tuple

import os

import torch

# The ESM-2 forward pass is CPU-heavy; if it grabs every core, the LLM's
# CPU half (llama3 is 50/50 CPU/GPU here) stalls and its call times out.
# MSA_ESM_THREADS caps it (unset = torch's own default).
_ESM_THREADS = os.environ.get("MSA_ESM_THREADS")
if _ESM_THREADS:
    torch.set_num_threads(int(_ESM_THREADS))

from shared.protein_embeddings import compute_residue_probabilities
from agent_a.core.extended_metrics import parse_sequences, compute_hill_numbers_per_column


def _compute_column_esm_conservation(alignment: str, prob_data: List[Dict]) -> List[Dict]:
    sequences = parse_sequences(alignment)
    if not sequences:
        return []

    aln_len = len(sequences[0])
    id_to_probs = {entry["id"]: entry for entry in prob_data}

    columns = []
    for col_idx in range(aln_len):
        col_residues = []
        col_conservations = []
        col_entropies = []

        for seq_idx, seq in enumerate(sequences):
            if col_idx >= len(seq):
                continue
            residue = seq[col_idx]
            if residue == "-":
                continue

            seq_id = None
            for entry in prob_data:
                if entry["sequence"].replace("-", "") == seq.replace("-", ""):
                    seq_id = entry["id"]
                    break

            if seq_id and seq_id in id_to_probs:
                probs = id_to_probs[seq_id]
                orig_pos = col_idx
                if col_idx < len(probs["conservation_score"]):
                    col_residues.append(residue)
                    col_conservations.append(probs["conservation_score"][orig_pos])
                    col_entropies.append(probs["entropy"][orig_pos])

        if col_conservations:
            columns.append({
                "column": col_idx + 1,
                "esm_conservation": round(sum(col_conservations) / len(col_conservations), 4),
                "esm_entropy": round(sum(col_entropies) / len(col_entropies), 4),
                "num_residues": len(col_residues),
            })
        else:
            columns.append({
                "column": col_idx + 1,
                "esm_conservation": 0.0,
                "esm_entropy": 0.0,
                "num_residues": 0,
            })

    return columns


def _pearson_correlation(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    std_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    std_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))

    if std_x == 0 or std_y == 0:
        return 0.0

    return cov / (std_x * std_y)


def analyze_conservation(alignment: str, prob_data: List[Dict],
                         conservation_threshold: float = 0.7,
                         hill_threshold: float = 5.0) -> Dict:
    esm_cols = _compute_column_esm_conservation(alignment, prob_data)
    hill_cols = compute_hill_numbers_per_column(alignment)

    paired = []
    for esm_col, hill_col in zip(esm_cols, hill_cols):
        if esm_col["num_residues"] >= 2 and hill_col.get("num_residues", 0) >= 2:
            paired.append((esm_col, hill_col))

    if not paired:
        return {
            "conservation_correlation": 0.0,
            "columns_analyzed": 0,
            "esm_misaligned_columns": [],
            "conserved_columns": 0,
            "variable_columns": 0,
        }

    esm_vals = [p[0]["esm_conservation"] for p in paired]
    observed_vals = [1.0 - min(p[1].get("hill_q1", 0) / 10.0, 1.0) for p in paired]

    correlation = _pearson_correlation(esm_vals, observed_vals)

    misaligned = []
    conserved_count = 0
    variable_count = 0

    for esm_col, hill_col in paired:
        esm_score = esm_col["esm_conservation"]
        hill_q1 = hill_col.get("hill_q1", 0)

        if esm_score > conservation_threshold:
            conserved_count += 1
        elif esm_score < 0.3:
            variable_count += 1

        if esm_score > conservation_threshold and hill_q1 > hill_threshold:
            misaligned.append({
                "column": esm_col["column"],
                "esm_conservation": esm_score,
                "observed_hill_q1": hill_q1,
                "gap_fraction": hill_col.get("gap_fraction", 0),
            })

    return {
        "conservation_correlation": round(correlation, 4),
        "columns_analyzed": len(paired),
        "esm_misaligned_columns": misaligned[:10],
        "conserved_columns": conserved_count,
        "variable_columns": variable_count,
    }


def _compute_position_gap_penalties(sequences: List[str], prob_data: List[Dict],
                                     gap_open: float, alpha: float) -> torch.Tensor:
    max_len = max(len(s) for s in sequences) if sequences else 0
    penalties = torch.full((max_len,), gap_open)

    id_to_probs = {entry["id"]: entry for entry in prob_data}

    for seq in sequences:
        for pos in range(len(seq)):
            if pos >= max_len:
                break
            for entry in prob_data:
                if entry["sequence"].replace("-", "") == seq.replace("-", ""):
                    if pos < len(entry["conservation_score"]):
                        cons = entry["conservation_score"][pos]
                        adjusted = gap_open * (1.0 + alpha * cons)
                        penalties[pos] = min(penalties[pos].item(), adjusted)
                    break

    return penalties


def _needleman_wunsch_with_position_gaps(
    seq1: str, seq2: str,
    embs1: torch.Tensor, embs2: torch.Tensor,
    gap_penalties1: torch.Tensor, gap_penalties2: torch.Tensor,
    gap_extend: float = -0.5
) -> Tuple[str, str, float]:
    from shared.protein_embeddings import cosine_similarity_matrix

    n = len(seq1)
    m = len(seq2)

    # penalties cover original (ungapped) positions only; the growing center
    # alignment can be longer — clamp to gap_extend beyond the table
    def _g(pen: torch.Tensor, idx: int) -> float:
        return pen[idx].item() if idx < pen.shape[0] else gap_extend

    res_sim = cosine_similarity_matrix(embs1, embs2) if embs1.numel() > 0 and embs2.numel() > 0 else torch.zeros(n, m)

    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        score[i][0] = score[i-1][0] + _g(gap_penalties1, i-1)
        trace[i][0] = 1
    for j in range(1, m + 1):
        score[0][j] = score[0][j-1] + _g(gap_penalties2, j-1)
        trace[0][j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = score[i-1][j-1] + res_sim[i-1, j-1].item()
            delete = score[i-1][j] + _g(gap_penalties1, i-1)
            insert = score[i][j-1] + _g(gap_penalties2, j-1)

            if match >= delete and match >= insert:
                score[i][j] = match
                trace[i][j] = 0
            elif delete >= insert:
                score[i][j] = delete
                trace[i][j] = 1
            else:
                score[i][j] = insert
                trace[i][j] = 2

    aligned1 = []
    aligned2 = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and trace[i][j] == 0:
            aligned1.append(seq1[i-1])
            aligned2.append(seq2[j-1])
            i -= 1
            j -= 1
        elif i > 0 and trace[i][j] == 1:
            aligned1.append(seq1[i-1])
            aligned2.append("-")
            i -= 1
        else:
            aligned1.append("-")
            aligned2.append(seq2[j-1])
            j -= 1

    aligned1.reverse()
    aligned2.reverse()
    return "".join(aligned1), "".join(aligned2), score[n][m]


def refine_gaps(fasta_text: str, alignment: str, alpha: float = 2.0,
                gap_open: float = -2.0, gap_extend: float = -0.5) -> Tuple[str, Dict]:
    """Greedy gap-run relocation on the BASE alignment guided by ESM embeddings.

    Keeps the input alignment's records, order, names and residue content
    intact — only moves existing gap runs to columns where the ESM residue
    embeddings of the column are more cohesive (or under other sequences'
    gaps).  This is a refinement, not a de-novo re-alignment: SP/TC vs the
    input alignment can shift only where gaps move.
    """
    from shared.protein_embeddings import compute_residue_embeddings, cosine_similarity_matrix

    sequences = parse_sequences(alignment)
    if not sequences or len(sequences) < 2:
        return alignment, {"gap_refined": False, "gap_changes": 0}
    headers = [ln[1:].strip() for ln in alignment.splitlines()
               if ln.startswith(">")]
    if len(headers) != len(sequences):
        headers = []
    L = len(sequences[0])
    if any(len(s) != L for s in sequences):
        return alignment, {"gap_refined": False, "gap_changes": 0,
                           "error": "ragged input"}

    print("  ESM refine: Computing residue embeddings...")
    residue_data = compute_residue_embeddings(fasta_text)
    emb_by_seq = {}
    for entry in residue_data:
        key = (entry.get("sequence") or "").replace("-", "").upper()
        if key and key not in emb_by_seq:
            emb_by_seq[key] = entry["embeddings"]
    seqs = [list(s) for s in sequences]
    n = len(seqs)
    embs = []
    posmap = []
    for r in range(n):
        embs.append(emb_by_seq.get(sequences[r].replace("-", "").upper(),
                                   torch.zeros(0)))
        pm, k = [], 0
        for c in range(L):
            if seqs[r][c] == "-":
                pm.append(-1)
            else:
                pm.append(k)
                k += 1
        posmap.append(pm)

    def col_cohesion(c: int) -> float:
        """Mean pairwise ESM cosine similarity of residues in column c."""
        vecs = []
        for r in range(n):
            k = posmap[r][c]
            if k >= 0 and embs[r].numel() > 0 and k < embs[r].shape[0]:
                vecs.append(embs[r][k])
        if len(vecs) < 2:
            return 0.0
        mat = torch.stack(vecs)
        sm = cosine_similarity_matrix(mat, mat)
        m = (sm.sum() - torch.trace(sm)).item()
        return m / (len(vecs) * (len(vecs) - 1))

    def gap_reward(r0: int, c: int) -> float:
        # prefer placing r0's gap under other sequences' gaps
        if seqs[r0][c] != "-":
            return 0.0
        others_gap = any(seqs[r][c] == "-" for r in range(n) if r != r0)
        return 0.05 if others_gap else 0.0

    def window_score(r0: int, a: int, b: int) -> float:
        return sum(col_cohesion(c) + gap_reward(r0, c)
                   for c in range(a, b))

    def move_run(row: list, s: int, e: int, d: int):
        g = e - s
        t = s + d
        if t < 0 or t + g > L or s < t < e:
            return None
        residues = row[:s] + row[e:]
        if t <= s:
            k = t
        else:                    # t >= e
            k = t - g
        out = residues[:k] + ["-"] * g + residues[k:]
        if len(out) != L:
            return None
        return out

    original_gaps = sum(s.count("-") for s in sequences)
    # runtime guards: long gap runs are terminal/huge (moving them buys
    # little and costs a lot of column rescoring), and the candidate budget
    # keeps a single case bounded.
    MAX_RUN = 30
    SHIFTS = (-1, 1)
    PASSES = 2
    BUDGET = 1500

    def posmap_of(row):
        pm, k = [], 0
        for ch in row:
            if ch == "-":
                pm.append(-1)
            else:
                pm.append(k)
                k += 1
        return pm

    def cohesion_cols(cols, pm_r0, r0):
        """Mean pairwise ESM cosine per column under a candidate row."""
        out = {}
        for c in cols:
            vecs = []
            for r in range(n):
                pm = pm_r0 if r == r0 else posmap[r]
                k = pm[c]
                if k >= 0 and embs[r].numel() > 0 and k < embs[r].shape[0]:
                    vecs.append(embs[r][k])
            if len(vecs) < 2:
                out[c] = 0.0
                continue
            mat = torch.stack(vecs)
            sm = cosine_similarity_matrix(mat, mat)
            out[c] = (sm.sum() - torch.trace(sm)).item() / \
                (len(vecs) * (len(vecs) - 1))
        return out

    def reward(r0, c, row):
        # prefer placing r0's gap under other sequences' gaps
        if row[c] != "-":
            return 0.0
        return 0.05 if any(seqs[r][c] == "-" for r in range(n) if r != r0) else 0.0

    # cached per-column scores for the current alignment state
    coh = cohesion_cols(range(L), posmap[0], 0)
    moves = 0
    budget = BUDGET

    for _pass in range(PASSES):
        changed = False
        for r0 in range(n):
            if budget <= 0:
                break
            row = seqs[r0]
            c = 0
            while c < L:
                if row[c] != "-":
                    c += 1
                    continue
                s0 = c
                while c < L and row[c] == "-":
                    c += 1
                e0 = c
                g = e0 - s0
                if g > MAX_RUN:
                    continue
                best = None
                best_delta = 1e-4
                for d in SHIFTS:
                    if budget <= 0:
                        break
                    cand = move_run(row, s0, e0, d)
                    if cand is None:
                        continue
                    budget -= 1
                    t0 = s0 + d
                    affected = set(range(s0, e0)) | set(range(t0, t0 + g))
                    pm_cand = posmap_of(cand)
                    after_coh = cohesion_cols(sorted(affected), pm_cand, r0)
                    before = sum(coh[c2] + reward(r0, c2, row)
                                 for c2 in affected)
                    after = sum(after_coh[c2] + reward(r0, c2, cand)
                                for c2 in affected)
                    delta = after - before
                    if delta > best_delta:
                        best_delta = delta
                        best = (cand, pm_cand, affected)
                if best is not None:
                    cand, pm_cand, affected = best
                    seqs[r0] = cand
                    posmap[r0] = pm_cand
                    row = cand
                    for c2 in affected:
                        coh[c2] = cohesion_cols([c2], pm_cand, r0)[c2]
                    moves += 1
                    changed = True
        if not changed:
            break

    refined_seqs = ["".join(s) for s in seqs]
    new_gaps = sum(s.count("-") for s in refined_seqs)
    output_lines = []
    for idx, seq in enumerate(refined_seqs):
        name = headers[idx] if headers else f"seq_{idx}"
        output_lines.append(f">{name}")
        for i in range(0, len(seq), 80):
            output_lines.append(seq[i:i + 80])
    refined_alignment = "\n".join(output_lines)

    return refined_alignment, {
        "gap_refined": moves > 0,
        "original_gaps": original_gaps,
        "new_gaps": new_gaps,
        "gap_changes": moves,
        "alpha": alpha,
    }


def generate_column_report(analysis: Dict, alignment: str) -> str:
    lines = []
    lines.append("=== ESM Conservation Analysis ===")
    lines.append("")
    corr = analysis.get("conservation_correlation", 0)
    if corr > 0.7:
        agreement = "ESM agrees with alignment"
    elif corr > 0.3:
        agreement = "ESM partially agrees with alignment"
    else:
        agreement = "ESM disagrees with alignment"
    lines.append(f"Overall correlation: r = {corr:.2f} ({agreement})")
    lines.append("")
    lines.append(f"Columns analyzed: {analysis.get('columns_analyzed', 0)}")
    lines.append(f"Conserved columns (ESM score > 0.7): {analysis.get('conserved_columns', 0)}")
    lines.append(f"Variable columns (ESM score < 0.3): {analysis.get('variable_columns', 0)}")

    misaligned = analysis.get("esm_misaligned_columns", [])
    lines.append(f"Misaligned columns (ESM disagrees): {len(misaligned)}")

    if misaligned:
        lines.append("")
        lines.append("Misaligned columns (ESM says conserved, alignment shows diversity):")
        for col in misaligned[:10]:
            lines.append(
                f"  Col {col['column']}: ESM={col['esm_conservation']:.2f}, "
                f"Hill_q1={col['observed_hill_q1']:.1f}, "
                f"gaps={col['gap_fraction']:.0%}"
            )
        lines.append("")
        lines.append("Recommendation: Consider re-alignment or trimming these columns")

    return "\n".join(lines)


def run_esm_analysis(fasta_text: str, alignment: str,
                     refine_gaps_flag: bool = False,
                     alpha: float = 2.0, report: bool = True) -> Dict:
    """report=False skips the probability/report pass (sweep only keeps the
    refined alignment; probabilities do not feed refine_gaps)."""
    final_alignment = alignment
    gap_info = {"gap_refined": False, "gap_changes": 0}
    analysis: Dict = {}
    rep = ""

    if report:
        print("\n  Running ESM probability analysis...")
        prob_data = compute_residue_probabilities(fasta_text)
        print("  Comparing ESM conservation vs observed conservation...")
        analysis = analyze_conservation(alignment, prob_data)

    if refine_gaps_flag:
        print("  Refining gap placement with ESM conservation scores...")
        final_alignment, gap_info = refine_gaps(fasta_text, alignment, alpha=alpha)
        analysis.update(gap_info)

    if report:
        rep = generate_column_report(analysis, final_alignment)
        print(f"\n{rep}\n")

    return {
        "analysis": analysis,
        "report": rep,
        "final_alignment": final_alignment,
    }
