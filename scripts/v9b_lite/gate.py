"""Parity gate of an engine against score_torch.py: correlation >= 0.999 and decision flips <= 0.3% on > 7000 clips.
usage: gate.py <engine.tsv> <reference.tsv>"""
import sys

import pandas as pd


def margins(path):
    d = pd.read_csv(path, sep="\t", header=None, quoting=3, dtype={0: str}).drop_duplicates(0).set_index(0)
    return d[3] - d[2]


ref = margins(sys.argv[2])
eng = margins(sys.argv[1]).reindex(ref.index)
flips = ((eng > 0) != (ref > 0)).mean()
print(f"n {len(ref)} corr {eng.corr(ref):.5f} max {(eng - ref).abs().max():.2f} flips {100 * flips:.2f}%")
ok = len(ref) > 7000 and eng.corr(ref) >= 0.999 and flips <= 0.003
print("GATE", "PASS" if ok else "FAIL")
sys.exit(not ok)
