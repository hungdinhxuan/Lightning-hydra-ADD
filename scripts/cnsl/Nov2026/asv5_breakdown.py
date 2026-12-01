"""Breakdown of an add-infer raw_score file on ASVspoof5 eval by codec group and attack.

Usage: python3 asv5_breakdown.py SCORE_FILE META_TSV
  SCORE_FILE: rel_filename \t spoof_logit \t bonafide_logit
  META_TSV:   file_id \t codec \t attack \t key
acc@0.5 = softmax P(bonafide) >= 0.5  <=>  bonafide_logit >= spoof_logit.
EER uses (bonafide_logit - spoof_logit) as the score (monotone in P(bonafide)).
"""
import sys
from collections import defaultdict

import numpy as np


def eer(bona, spoof):
    if len(bona) == 0 or len(spoof) == 0:
        return float("nan"), float("nan")
    s = np.concatenate([bona, spoof])
    y = np.concatenate([np.ones(len(bona)), np.zeros(len(spoof))])
    order = np.argsort(s, kind="mergesort")
    y = y[order]
    s = s[order]
    # threshold after i-th lowest: FRR = bona <= t / nb, FAR = spoof > t / ns
    frr = np.concatenate([[0], np.cumsum(y)]) / len(bona)
    far = 1 - np.concatenate([[0], np.cumsum(1 - y)]) / len(spoof)
    i = np.argmin(np.abs(frr - far))
    thr = s[max(i - 1, 0)]
    return 100 * (frr[i] + far[i]) / 2, thr


def row(name, b, sp):
    b, sp = np.asarray(b), np.asarray(sp)
    e, thr = eer(b, sp)
    n = len(b) + len(sp)
    bacc = 100 * np.mean(b >= 0) if len(b) else float("nan")
    sacc = 100 * np.mean(sp < 0) if len(sp) else float("nan")
    acc = 100 * ((b >= 0).sum() + (sp < 0).sum()) / n
    # threshold printed as P(bonafide) at EER point
    pthr = 1 / (1 + np.exp(-thr)) if np.isfinite(thr) else float("nan")
    return f"| {name} | {n:,} | {len(b):,} | {len(sp):,} | {e:.2f} | {acc:.2f} | {bacc:.2f} | {sacc:.2f} | {pthr:.3f} |"


def main():
    scores = {}
    for line in open(sys.argv[1]):
        p = line.rstrip("\n").split("\t")
        if len(p) != 3:
            continue
        key = p[0].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        scores[key] = float(p[2]) - float(p[1])
    groups = defaultdict(lambda: ([], []))
    att = defaultdict(lambda: defaultdict(list))
    missing = 0
    for line in open(sys.argv[2]):
        fid, codec, attack, key = line.rstrip("\n").split("\t")
        if fid not in scores:
            missing += 1
            continue
        s = scores[fid]
        cg = "no-codec" if codec == "-" else ("neural (C04,C07)" if codec in ("C04", "C07") else "other codec")
        idx = 0 if key == "bonafide" else 1
        for g in ("ALL", cg, f"codec {codec}"):
            groups[g][idx].append(s)
        if key == "spoof":
            att[attack][cg].append(s)
            att[attack]["ALL"].append(s)
    print(f"scored={len(scores):,} missing_from_scores={missing:,}\n")
    hdr = "| group | n | bona | spoof | EER % | acc@0.5 % | bona-acc % | spoof-acc % | P(bona) thr@EER |\n|---|---|---|---|---|---|---|---|---|"
    print(hdr)
    for g in ("ALL", "no-codec", "neural (C04,C07)", "other codec"):
        print(row(g, *groups[g]))
    print("\nPer codec:\n" + hdr)
    for g in sorted(k for k in groups if k.startswith("codec ")):
        print(row(g, *groups[g]))
    print("\nPer attack: spoof-acc @0.5 (% detected as spoof); EER vs bona of same codec group\n")
    print("| attack | n | spoof-acc ALL | EER ALL | spoof-acc no-codec | spoof-acc neural | spoof-acc other |\n|---|---|---|---|---|---|---|")
    for a in sorted(att):
        d = att[a]
        sa = lambda k: f"{100*np.mean(np.asarray(d[k]) < 0):.2f}" if d.get(k) else "-"
        e, _ = eer(np.asarray(groups["ALL"][0]), np.asarray(d["ALL"]))
        print(f"| {a} | {len(d['ALL']):,} | {sa('ALL')} | {e:.2f} | {sa('no-codec')} | {sa('neural (C04,C07)')} | {sa('other codec')} |")


if __name__ == "__main__":
    main()
