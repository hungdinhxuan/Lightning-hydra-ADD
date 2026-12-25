"""Remove the closed units of a pruning checkpoint: shrink_w2vbert.py <stage-1 ckpt> <num_layers> <out ckpt>"""
import sys

import rootutils
import torch
from transformers import Wav2Vec2BertConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from src.models.components.w2vbert_mhasp import Model  # noqa: E402
from src.models.components.w2vbert_prune import Gates, fit_shapes, shrink  # noqa: E402

ckpt, layers, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
frontend = {"config": Wav2Vec2BertConfig.from_pretrained("facebook/w2v-bert-2.0"), "num_layers": layers}
net = Model({}, frontend)
gates = Gates(net.encoder)
gates.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("gates.")}, strict=True)
small = shrink({k[4:]: v for k, v in sd.items() if k.startswith("net.")}, gates)
for i in range(layers):
    row = {name: f"{int(gates.mask(g).sum())}/{n}" for g, (j, name, n, _, _) in enumerate(gates.info) if j == i}
    print(i, row)
net = Model({}, frontend)
fit_shapes(net, small)
net.load_state_dict(small, strict=True)
print(f"parameters {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")
torch.save({"state_dict": {f"net.{k}": v.clone() for k, v in small.items()}}, out)
