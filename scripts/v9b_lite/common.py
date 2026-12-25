"""Shared helpers of the v9b-lite scripts. Import-light: the TensorRT environment has neither transformers nor rootutils."""
import numpy as np
import soundfile as sf
import soxr

SR, HEAD, MIN = 16000, 160000, 1600  # bench34 protocol: first 10 s, at least 0.1 s


def read_clip(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        x = soxr.resample(x, sr, SR)
    x = x[:HEAD]
    return np.ascontiguousarray(np.pad(x, (0, max(0, MIN - len(x)))), dtype=np.float32)


def read_list(path):
    """[(key, audio path)] of a `key<TAB>path` list."""
    with open(path) as f:
        return [tuple(line.rstrip("\n").split("\t")[:2]) for line in f if line.strip()]


def score_line(key, logits):
    return f"{key}\t10\t{logits[0]:.5f}\t{logits[1]:.5f}\n"  # logits: spoof, bona


def load_model(ckpt, attn=None):
    """Student of any depth / width from a training or pruning checkpoint (CPU, eval)."""
    import rootutils

    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
    import torch
    from transformers import Wav2Vec2BertConfig

    from src.models.components.w2vbert_mhasp import Model
    from src.models.components.w2vbert_prune import fit_shapes

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    args = {"config": Wav2Vec2BertConfig.from_pretrained("facebook/w2v-bert-2.0"), "num_layers": len(sd["layer_weights"]) - 1}
    if attn:
        args["attn_implementation"] = attn
    m = Model({}, args)
    fit_shapes(m, sd)
    m.load_state_dict(sd, strict=True)
    return m.eval()
