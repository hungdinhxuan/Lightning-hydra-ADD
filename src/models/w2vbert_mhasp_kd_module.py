"""Depth-cut w2v-BERT + MHASP student distilled from the full model (v9b-lite).

The student is the teacher's first ``args.frontend.num_layers`` conformer blocks plus its layer-mix weights,
pooling and head. Loss per utterance, normalised like the parent's ``utterance`` cross-entropy:

    ce_weight * CE + kd_weight * T^2 * KL(teacher || student) + feat_weight * (0.5 * MSE + 1 - cos)

The feature term compares the layer-mixed frames (the softmax-weighted sum over all layers that the pooling sees):
add-lite's stack-and-pool recipe, with the teacher's own trained mixing weights as the fixed target.
"""

from typing import Dict

import torch
import torch.nn.functional as F
from transformers import Wav2Vec2BertConfig

from src.models.components.w2vbert_mhasp import Model
from src.models.components.w2vbert_prune import Gates, fit_shapes
from src.models.w2vbert_mhasp_module import W2VBertMHASPLitModule


def student_state(teacher: Dict[str, torch.Tensor], num_layers: int) -> Dict[str, torch.Tensor]:
    """Teacher weights the depth-cut student keeps (first ``num_layers`` blocks, sliced layer-mix weights)."""
    pre, out = "encoder.encoder.layers.", {}
    for k, v in teacher.items():
        if k.startswith(pre) and int(k[len(pre) :].split(".")[0]) >= num_layers:
            continue
        out[k] = v[: num_layers + 1].clone() if k == "layer_weights" else v
    return out


class W2VBertMHASPKDLitModule(W2VBertMHASPLitModule):
    def init_model(self, **kwargs) -> torch.nn.Module:
        return Model(self.args.get("head"), frontend=self._frontend())

    def _frontend(self) -> dict:
        """Frontend args with an explicit config: teacher_ckpt overwrites every weight, so the SSL weights are not needed."""
        f = dict(self.args.get("frontend"))
        if f.get("config") is None:
            f["config"] = Wav2Vec2BertConfig.from_pretrained(f.get("pretrained", "facebook/w2v-bert-2.0"))
        return f

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        frontend = self._frontend()
        num_layers = frontend.pop("num_layers")
        frontend["gradient_checkpointing"] = False
        weights = None
        if ckpt := self.kwargs.get("teacher_ckpt"):
            sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
            weights = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
            frontend["num_layers"] = len(weights["layer_weights"]) - 1
        teacher = Model(self.args.get("head"), frontend=frontend)
        if weights:
            teacher.load_state_dict(weights, strict=True)
        student = student_state(teacher.state_dict(), num_layers)
        if ckpt := self.kwargs.get("student_ckpt"):  # start from an earlier student, pruned or not
            sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
            student = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
            fit_shapes(self.net, student)
        self.net.load_state_dict(student, strict=True)
        # outside the module tree: not optimised, not wrapped by DDP, not in checkpoints
        object.__setattr__(self, "teacher", teacher.eval().requires_grad_(False))

    def on_fit_start(self) -> None:
        super().on_fit_start()
        self.teacher.to(self.device)

    def model_step(self, batch):
        wav, lengths, targets = batch[0], batch[1], batch[2]
        with torch.no_grad():
            t_x, t_mask, t_hs = self.teacher.frames(wav, lengths, states=True)
            t_logits = self.teacher.cls(self.teacher.proj(self.teacher.pool(t_x, t_mask)))
        s_x, mask, s_hs = self.net.frames(wav, lengths, states=True)
        logits = self.net.cls(self.net.proj(self.net.pool(s_x, mask)))

        kw, T = self.kwargs, float(self.kwargs.get("kd_temperature", 4.0))
        kl = F.kl_div(F.log_softmax(logits.float() / T, 1), F.log_softmax(t_logits.float() / T, 1),
                      reduction="none", log_target=True).sum(1) * T * T
        feat = self._feature_loss(s_x, t_x, mask)
        norm = float(kw["loss_utterance_norm"])
        ce, kl_n, feat_n = self._loss(logits, targets), kl.sum() / norm, feat.sum() / norm
        self.log_dict({"train/ce": ce.detach(), "train/kd": kl_n.detach(), "train/feat": feat_n.detach()})
        loss = kw.get("ce_weight", 0.5) * ce + kw.get("kd_weight", 1.0) * kl_n + kw.get("feat_weight", 1.0) * feat_n
        if w := kw.get("layer_weight", 0.0):  # every block against the same block of an equally deep teacher
            layers = sum(self._feature_loss(s, t, mask).sum() for s, t in zip(s_hs, t_hs, strict=True)) / len(s_hs) / norm
            self.log_dict({"train/layers": layers.detach()})
            loss = loss + w * layers
        return loss, torch.argmax(logits, dim=1), targets

    @staticmethod
    def _feature_loss(s: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """0.5 * MSE + 1 - cos per frame, averaged over the valid frames of each utterance -> [B]."""
        s, t, m = s.float(), t.float(), mask.float()
        frame = 0.5 * (s - t).pow(2).mean(-1) + 1 - F.cosine_similarity(s, t, dim=-1)
        return (frame * m).sum(1) / m.sum(1).clamp(min=1)


class W2VBertMHASPPruneLitModule(W2VBertMHASPKDLitModule):
    """Same distillation while the least important units are closed until ``target_params`` parameters are left.

    The size follows target + (full - target) * (1 - step / prune_steps)^3, updated every ``prune_every`` steps.
    ``shrink`` then removes the closed units.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gates = Gates(self.net.encoder, self.kwargs.get("prune_floor"))
        self.full_params = sum(p.numel() for p in self.net.parameters())
        self.fixed_params = self.full_params - self.gates.open_params()
        self._pruned_at = 0

    def model_step(self, batch):
        step, every = self.global_step, self.kwargs.get("prune_every", 50)
        if step % every == 0 and step > self._pruned_at:
            self._pruned_at, goal = step, self.kwargs["target_params"]
            left = max(0.0, 1 - step / self.kwargs["prune_steps"]) ** 3
            self.gates.prune_to(goal + (self.full_params - goal) * left - self.fixed_params)
        out = super().model_step(batch)
        self.log_dict({"prune/params_m": (self.gates.open_params() + self.fixed_params) / 1e6})
        return out
