"""EER metrics for development-set validation (model selection uses ``macro_eer``).

Scores follow the repo convention: higher = more bona fide (label 1).

``macro_eer``: one EER per (corpus, label) cell -- that cell's samples against
*all* samples of the opposite label -- averaged over cells with at least
``min_cell`` samples. Spoof cells measure "is this attack separated from bona
fide speech", bona fide cells measure "is this recording domain separated from
spoofs"; both failure modes count equally, whatever each corpus' size. Pooled
EER would be dominated by the largest corpora.

``macro_eer_bal``: the same, but the opposite-label pool is reweighted so every
(corpus, label) cell in it carries equal total weight (1 / cell size per sample;
cells below ``min_cell`` get weight 0). Without it the pool is dominated by the
largest dev corpora (on v6.0.0 dev, MLAAD_v6 is 31 % of all spoofs), so one
corpus regressing moves every bona cell's EER.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def eer(bona: np.ndarray, spoof: np.ndarray, w_bona: np.ndarray = None,
        w_spoof: np.ndarray = None) -> Tuple[float, float]:
    """(EER, threshold) for bona fide vs spoof scores; same definition as
    ``scripts/eval_metrics_DF.compute_eer`` (mean of FRR/FAR at the closest point).
    Optional per-sample weights turn FRR / FAR into weighted fractions."""
    bona = np.asarray(bona, dtype=np.float64)
    spoof = np.asarray(spoof, dtype=np.float64)
    if bona.size == 0 or spoof.size == 0:
        return float("nan"), float("nan")
    wb = np.ones(bona.size) if w_bona is None else np.asarray(w_bona, dtype=np.float64)
    ws = np.ones(spoof.size) if w_spoof is None else np.asarray(w_spoof, dtype=np.float64)
    scores = np.concatenate([bona, spoof])
    labels = np.concatenate([np.ones(bona.size), np.zeros(spoof.size)])
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    w = np.concatenate([wb, ws])[order]
    # threshold just above sorted score i: FRR = bona at or below it, FAR = spoof above it
    frr = np.concatenate([[0.0], np.cumsum(w * labels) / wb.sum()])
    far = np.concatenate([[1.0], 1.0 - np.cumsum(w * (1 - labels)) / ws.sum()])
    thresholds = np.concatenate([[scores[order[0]] - 1e-3], scores[order]])
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(thresholds[i])


def macro_eer(
    scores: Sequence[float], labels: Sequence[int], corpora: Sequence[str], min_cell: int = 50
) -> Dict[str, float]:
    """Pooled EER, macro EER and per-cell EERs (keys ``eer/<corpus>/<bona|spoof>``), plus the
    cell-balanced variants (``pooled_eer_bal``, ``macro_eer_bal``, ``eer_bal/<corpus>/<label>``)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    corpora = np.asarray(corpora, dtype=object)
    # per-sample weight 1 / (its cell size) for cells with >= min_cell samples, else 0
    weight = np.zeros(scores.size)
    for corpus in set(corpora.tolist()):
        for label in (0, 1):
            m = (corpora == corpus) & (labels == label)
            if m.sum() >= min_cell:
                weight[m] = 1.0 / m.sum()
    bona_all, spoof_all = scores[labels == 1], scores[labels == 0]
    wb_all, ws_all = weight[labels == 1], weight[labels == 0]
    out: Dict[str, float] = {"pooled_eer": eer(bona_all, spoof_all)[0]}
    balanced = wb_all.sum() > 0 and ws_all.sum() > 0
    out["pooled_eer_bal"] = eer(bona_all, spoof_all, wb_all, ws_all)[0] if balanced else float("nan")
    cells, cells_bal = [], []
    for corpus in sorted(set(corpora.tolist())):
        for label, name in ((1, "bona"), (0, "spoof")):
            sel = scores[(corpora == corpus) & (labels == label)]
            if sel.size < min_cell:
                continue
            value = eer(sel, spoof_all)[0] if label == 1 else eer(bona_all, sel)[0]
            out[f"eer/{corpus}/{name}"] = value
            cells.append(value)
            if balanced:
                value = (eer(sel, spoof_all, w_spoof=ws_all)[0] if label == 1
                         else eer(bona_all, sel, w_bona=wb_all)[0])
                out[f"eer_bal/{corpus}/{name}"] = value
                cells_bal.append(value)
    out["macro_eer"] = float(np.mean(cells)) if cells else float("nan")
    out["macro_eer_bal"] = float(np.mean(cells_bal)) if cells_bal else float("nan")
    out["n_cells"] = float(len(cells))
    return out
