"""Muon for 2-D hidden weight matrices plus AdamW for everything else, in one optimizer.

Muon (Jordan et al. 2024, https://kellerjordan.github.io/posts/muon/) replaces each
matrix update by the orthogonalised Nesterov momentum (Newton-Schulz iteration).
The update is rescaled by 0.2 * sqrt(max(rows, cols)) so its RMS matches AdamW's
(Liu et al. 2025, "Muon is Scalable for LLM Training"); the AdamW learning rate and
weight decay can therefore be reused unchanged. Param groups with ``use_muon=False``
(biases, norms, convolutions, the classifier head) get plain AdamW.

torch >= 2.9 ships ``torch.optim.Muon``; this exists because the repo pins torch 2.8,
and a single optimizer object lets Lightning's one LR scheduler drive both kinds.
"""

import torch


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately orthogonalise a matrix (quintic Newton-Schulz, bf16)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if transposed else x


class MuonAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, betas=betas, eps=eps, use_muon=False)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                (self._muon if group["use_muon"] else self._adamw)(group, params)
        return loss

    def _muon(self, group, params) -> None:
        lr, wd, beta = group["lr"], group["weight_decay"], group["momentum"]
        by_shape = {}
        for p in params:
            state = self.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p)
            by_shape.setdefault(p.shape, []).append(p)
        # one batched Newton-Schulz per weight shape (XLS-R has 24 copies of each)
        for shape, ps in by_shape.items():
            grads = [p.grad for p in ps]
            bufs = [self.state[p]["momentum_buffer"] for p in ps]
            torch._foreach_lerp_(bufs, grads, 1 - beta)
            g = torch.stack(grads).lerp_(torch.stack(bufs), beta) if group["nesterov"] else torch.stack(bufs)
            update = zeropower_via_newtonschulz5(g, group["ns_steps"]).to(ps[0].dtype)
            torch._foreach_mul_(ps, 1 - lr * wd)
            torch._foreach_add_(ps, update.unbind(0), alpha=-lr * 0.2 * max(shape) ** 0.5)

    def _adamw(self, group, params) -> None:
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        b1, b2 = group["betas"]
        states = [self.state[p] for p in params]
        for p, state in zip(params, states):
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
        grads = [p.grad for p in params]
        m = [s["exp_avg"] for s in states]
        v = [s["exp_avg_sq"] for s in states]
        torch._foreach_mul_(params, 1 - lr * wd)
        torch._foreach_lerp_(m, grads, 1 - b1)
        torch._foreach_mul_(v, b2)
        torch._foreach_addcmul_(v, grads, grads, value=1 - b2)
        denom = torch._foreach_sqrt(v)
        torch._foreach_div_(denom, [(1 - b2 ** s["step"]) ** 0.5 for s in states])
        torch._foreach_add_(denom, eps)
        torch._foreach_addcdiv_(params, m, denom, [-lr / (1 - b1 ** s["step"]) for s in states])
