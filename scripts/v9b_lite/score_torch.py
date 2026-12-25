"""FP32 PyTorch reference scores on one GPU. usage: score_torch.py <ckpt> <list> <out.tsv> [shard] [shards] [--fbank32]
The fbank runs in FP64: its FP32 convolution loses the near-silent bands of band-limited clips (MP3, telephone), which alone
flips 0.31% of decisions on the GPU. ``--fbank32`` keeps the training-time FP32 fbank."""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from common import load_model, read_clip, read_list, score_line


def double_fbank(fb):
    """Recompute the fbank kernel (DC removal, pre-emphasis, Povey window, DFT) and run the module in FP64."""
    n = fb.frame
    dc = np.eye(n) - np.full((n, n), 1 / n)
    pre = np.eye(n)
    pre[np.arange(1, n), np.arange(n - 1)] = -0.97
    pre[0, 0] = 1 - 0.97
    k = np.arange(fb.n_fft // 2 + 1)[:, None] * np.arange(n)[None] * 2 * np.pi / fb.n_fft
    lin = np.diag(np.hanning(n) ** 0.85) @ pre @ dc
    kernel = np.concatenate([np.cos(k) @ lin, -np.sin(k) @ lin])[:, None]
    assert np.abs(kernel - fb.kernel.cpu().numpy()).max() < 1e-6
    kernel, forward, conv = torch.from_numpy(kernel).to(fb.kernel.device), fb.forward, F.conv1d
    fb.mel = fb.mel.double()

    def run(wav, lengths=None):
        F.conv1d = lambda x, _, stride: conv(x.double(), kernel, stride=stride)
        try:
            feats, mask = forward(wav, lengths)
        finally:
            F.conv1d = conv
        return feats.float(), mask

    fb.forward = run


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--fbank32"]
    shard, shards = (int(a) for a in args[3:5]) if len(args) > 3 else (0, 1)
    m = load_model(args[0]).cuda()
    if "--fbank32" not in sys.argv:
        double_fbank(m.fbank)
    with open(args[2], "w") as o, torch.no_grad():
        for key, path in read_list(args[1])[shard::shards]:
            o.write(score_line(key, m(torch.from_numpy(read_clip(path))[None].cuda())[0].tolist()))
