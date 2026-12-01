"""Build the ASVspoof5 novel pool + replay protocol for the plan/Nov_11_2026.md "2b" run.

Novel = ASVspoof5 train utterances the 15_May corpus does not already hold (all bona fide,
plus as many spoof drawn evenly over A01-A08), and a dev subset (bona/spoof, stratified by
attack) in two copies: clean, and one fixed telephony-codec pass per file. Both classes are
treated the same way: leading/trailing silence trimmed with librosa, nothing else, so no
class-dependent preprocessing can become a shortcut.

Output layout (under --out):
  novel/{train,dev,dev_codec}/<utt>.wav     16 kHz PCM16
  root/                                     data_dir for the run: one symlink per corpus
                                            top-level entry, plus asv5_novel -> ../novel
  protocols/novel_protocol.txt              "<rel path> <train|dev> <bonafide|spoof>"
  protocols/replay_protocol.txt             copy of the corpus protocol

Usage:
  TELEPHONY_FFMPEG=... python scripts/prepare_asv5_novel.py \
      --asv5 /data/Datasets/ASVspoof5 --corpus /data/Datasets/dsd_corpus_pool_13May2026 \
      --corpus-protocol 15_May_full.txt --out /data/hungdx/asv5_cl

Arm 2c adds A09-A16 spoof from 80% of dev speakers and draws the dev subset from the rest:
  ... --dev-train-frac 0.8 --protocol-name novel_protocol_2c.txt
"""
import argparse
import collections
import os
import random
import re
import shutil
import zlib
from multiprocessing import Pool

import librosa
import numpy as np
import soundfile as sf

from src.data.components import telephony_codec as tc

SR = 16000
MIN_KEEP_SEC = 0.5


def read_tsv(path):
    rows = []
    for line in open(path):
        p = line.split()
        rows.append(dict(spk=p[0], utt=p[1], attack=p[7], key=p[8]))
    return rows


def corpus_utts(protocol):
    seen = set()
    for line in open(protocol):
        if "asvspoof5" not in line.lower():
            continue
        m = re.search(r"/([TD]_\d{10})", line)
        if m:
            seen.add(m.group(1))
    return seen


def stratified(rows, n, rng):
    """n rows spread evenly over attacks (remainder to the first attacks)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["attack"]].append(r)
    attacks = sorted(by)
    out = []
    for i, a in enumerate(attacks):
        k = n // len(attacks) + (1 if i < n % len(attacks) else 0)
        out += rng.sample(by[a], min(k, len(by[a])))
    return out


def trim(src):
    x, _ = librosa.load(src, sr=SR, mono=True)
    y, _ = librosa.effects.trim(x, top_db=ARGS.top_db)
    return y if len(y) >= MIN_KEEP_SEC * SR else x


def job(task):
    src, dst, codec = task
    if os.path.exists(dst):
        return dst, 0
    y = trim(src)
    if codec:
        # One fixed draw per file, so the codec dev set is identical across runs.
        rng = np.random.default_rng(zlib.crc32(os.path.basename(dst).encode()))
        name = str(rng.choice(list(tc.CODECS)))
        rate = int(rng.choice(tc.CODECS[name]["bitrates"]))
        y, _ = tc.telephony_augment(y.astype(np.float32), SR, name, rate, tc.draw_network(rng), rng)
    sf.write(dst, y, SR, subtype="PCM_16")
    return dst, len(y)


def main():
    rng = random.Random(ARGS.seed)
    seen = corpus_utts(os.path.join(ARGS.corpus, ARGS.corpus_protocol))
    train = [r for r in read_tsv(os.path.join(ARGS.asv5, "ASVspoof5.train.tsv")) if r["utt"] not in seen]
    dev = [r for r in read_tsv(os.path.join(ARGS.asv5, "ASVspoof5.dev.track_1.tsv")) if r["utt"] not in seen]

    tr_bona = [r for r in train if r["key"] == "bonafide"]
    tr_spoof = stratified([r for r in train if r["key"] == "spoof"], len(tr_bona), rng)
    if ARGS.dev_train_frac > 0:
        # Move a speaker-disjoint share of dev into training for its attacks (A09-A16), as many
        # spoof as there is train bona fide; the dev subset is then drawn from the other speakers.
        spk = sorted({r["spk"] for r in dev})
        rng.shuffle(spk)
        tr_spk = set(spk[:int(len(spk) * ARGS.dev_train_frac)])
        tr_spoof += stratified([r for r in dev if r["spk"] in tr_spk and r["key"] == "spoof"], len(tr_bona), rng)
        dev = [r for r in dev if r["spk"] not in tr_spk]
        print(f"dev speakers: {len(tr_spk)} to train, {len(spk) - len(tr_spk)} held out")
    dv_bona = rng.sample([r for r in dev if r["key"] == "bonafide"], ARGS.n_dev)
    dv_spoof = stratified([r for r in dev if r["key"] == "spoof"], ARGS.n_dev, rng)
    print(f"corpus already holds {len(seen)} ASVspoof5 utterances")
    print(f"train bona {len(tr_bona)} spoof {len(tr_spoof)} | dev bona {len(dv_bona)} spoof {len(dv_spoof)} (x2 with codec)")

    novel = os.path.join(ARGS.out, "novel")
    for d in ("train", "dev", "dev_codec"):
        os.makedirs(os.path.join(novel, d), exist_ok=True)
    tasks, proto = [], []
    for rows, split, sub in ((tr_bona + tr_spoof, "train", "train"),
                             (dv_bona + dv_spoof, "dev", "dev"),
                             (dv_bona + dv_spoof, "dev_codec", "dev")):
        for r in rows:
            name = r["utt"] + ("_tc" if split == "dev_codec" else "") + ".wav"
            flac = "flac_T" if r["utt"].startswith("T_") else "flac_D"
            tasks.append((os.path.join(ARGS.asv5, flac, r["utt"] + ".flac"),
                          os.path.join(novel, split, name), split == "dev_codec"))
            proto.append(f"asv5_novel/{split}/{name} {sub} {r['key']}")

    with Pool(ARGS.workers) as pool:
        lens = [n for _, n in pool.imap_unordered(job, tasks, chunksize=16) if n]
    if lens:
        print(f"wrote {len(lens)} files, mean {np.mean(lens) / SR:.2f}s")

    os.makedirs(os.path.join(ARGS.out, "protocols"), exist_ok=True)
    with open(os.path.join(ARGS.out, "protocols", ARGS.protocol_name), "w") as f:
        f.write("\n".join(proto) + "\n")
    shutil.copy(os.path.join(ARGS.corpus, ARGS.corpus_protocol),
                os.path.join(ARGS.out, "protocols", "replay_protocol.txt"))

    root = os.path.join(ARGS.out, "root")
    os.makedirs(root, exist_ok=True)
    for entry in os.listdir(ARGS.corpus):
        link = os.path.join(root, entry)
        if not os.path.lexists(link):
            os.symlink(os.path.join(ARGS.corpus, entry), link)
    if not os.path.lexists(os.path.join(root, "asv5_novel")):
        os.symlink(novel, os.path.join(root, "asv5_novel"))
    print("done:", ARGS.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asv5", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--corpus-protocol", default="15_May_full.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-db", type=float, default=40.0)
    ap.add_argument("--n-dev", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--dev-train-frac", type=float, default=0.0,
                    help="share of dev speakers whose spoof joins training (0 = arm 2b)")
    ap.add_argument("--protocol-name", default="novel_protocol.txt")
    ARGS = ap.parse_args()
    main()
