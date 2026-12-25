"""Structured OBS / ZipLM-style pruning of a w2v-BERT + MHASP student with a least-squares refit.

  obs_prune.py blocks <cal.pt> <dense.ckpt> <in.ckpt> <target M params> <out.ckpt>   FFN units, heads, conv channels
  obs_prune.py head   <cal.pt> <dense.ckpt> <in.ckpt> <out.ckpt>                     MLP head 1536-1024-512 -> 256-128-64

``dense`` is the unpruned model (lite12): the refit target and the reference of the printed agreement. ``in`` may be ``dense``.
Units are removed one by one by the exact increase of a quadratic loss (inverse input covariance). The output metric adds the
gradient second moment of the bona-spoof margin to the plain feature variance: pruning on feature variance alone costs twice
the KD loss. The hidden size stays 1024. The last 20 calibration batches are held out for the printed agreement.
"""
import copy
import sys
import time

import torch
import torch.nn.functional as F
from common import load_model

NAMES = ("ffn1", "heads", "conv", "ffn2")  # order of the residual branches in a block
SCALE = {"ffn1": 0.5, "ffn2": 0.5, "heads": 1.0, "conv": 1.0}  # weight of the branch in the residual sum
WIDTH = {"ffn1": 1, "ffn2": 1, "heads": 64, "conv": 1}  # inputs of the output projection per unit
COST = {"ffn1": 2049, "ffn2": 2049, "heads": 64 * (4 * 1024 + 3), "conv": 3 * 1024 + 33}  # parameters per unit
HEAD_WIDTHS = (256, 128, 64)


def amp():
    return torch.autocast("cuda", torch.bfloat16)


def load(path):
    return load_model(path).cuda().requires_grad_(False)


def save(m, path):
    print("params", sum(p.numel() for p in m.parameters()) / 1e6)
    torch.save({"state_dict": {f"net.{k}": v.cpu().clone() for k, v in m.state_dict().items()}}, path)


def reshape(m, sd):
    from src.models.components.w2vbert_prune import fit_shapes

    fit_shapes(m, sd)
    m.load_state_dict(sd, strict=True)
    m.cuda().eval().requires_grad_(False)


def out_proj(layer, name):
    return {"ffn1": layer.ffn1.output_dense, "ffn2": layer.ffn2.output_dense, "heads": layer.self_attn.linear_out,
            "conv": layer.conv_module.pointwise_conv2}[name]


def out_weight(layer, name):
    w = out_proj(layer, name).weight
    return (w[:, :, 0] if w.ndim == 3 else w).detach()


def branch(l, name, h, attn_mask, conv_mask):
    """Residual branch output (without the FFN's 0.5) and the input of its output projection, both [B, T, *]."""
    box = []
    hook = out_proj(l, name).register_forward_pre_hook(lambda _, x: box.append(x[0]))
    with amp():
        if name in ("ffn1", "ffn2"):
            y = getattr(l, name)(getattr(l, f"{name}_layer_norm")(h))
        elif name == "conv":
            y = l.conv_module(h, attention_mask=conv_mask)
        else:
            y = l.self_attn(hidden_states=l.self_attn_layer_norm(h), attention_mask=attn_mask, relative_position_embeddings=None)[0]
    hook.remove()
    x = box[0]
    return y.float(), (x.transpose(1, 2) if name == "conv" else x).float()


class Cov:
    def __init__(self):
        self.n = 0
        self.xx = self.x = 0

    def add(self, x):
        x = x.double() if x.shape[1] <= 1024 else x
        self.n += len(x)
        self.xx = self.xx + (x.T @ x).double()
        self.x = self.x + x.sum(0).double()

    def get(self, center):
        m = self.x / self.n
        return self.xx / self.n - (torch.outer(m, m) if center else 0)


def obs(H, W, width, keep):
    """Remove groups of ``width`` inputs of W one by one until ``keep`` are left -> removal order, error added by each."""
    n = len(H)
    lam = 1e-3 * H.diagonal().mean()
    inv = torch.linalg.inv(H + lam * torch.eye(n, device=H.device, dtype=H.dtype)).float()
    W = W.float().clone()
    alive = torch.ones(n // width, dtype=torch.bool, device=H.device)
    order, errs = [], []
    for _ in range(n // width - keep):
        if width == 1:
            e = W.pow(2).sum(0) / inv.diagonal().clamp(min=1e-12)
            e[~alive] = float("inf")
            j = int(e.argmin())
            d, err = inv[j, j].clone(), float(e[j])
            W -= torch.outer(W[:, j], inv[j]) / d
            r = inv[j].clone()
            inv -= torch.outer(r, r) / d
            inv[j] = 0
            inv[:, j] = 0
            W[:, j] = 0
        else:
            best = None
            for g in alive.nonzero().flatten().tolist():
                s = slice(g * width, (g + 1) * width)
                q = torch.linalg.solve(inv[s, s].double(), W[:, s].T.double())
                v = float((W[:, s].T.double() * q).sum())
                if best is None or v < best[0]:
                    best = (v, g, q)
            err, j, q = best
            s = slice(j * width, (j + 1) * width)
            W -= (inv[:, s].double() @ q).T.float()
            inv -= (inv[:, s].double() @ torch.linalg.solve(inv[s, s].double(), inv[s, :].double())).float()
            inv[s] = 0
            inv[:, s] = 0
            W[:, s] = 0
        alive[j] = False
        order.append(j)
        errs.append(err)
    return order, errs


def kept_units(order, n):
    k = torch.ones(n, dtype=torch.bool)
    k[order] = False
    return k.nonzero().flatten()


def agreement(m, dense, batches):
    """Distillation losses and decision flips of ``m`` against the dense model."""
    layer = kd = n = flips = right = 0
    for w, ln, y in batches:
        w, ln, y = w.float().cuda(), ln.cuda(), y.cuda()
        with amp():
            tx, k, th = dense.frames(w, ln, states=True)
            sx, _, sh = m.frames(w, ln, states=True)
            tl, sl = (q.cls(q.proj(q.pool(z, k))).float() for q, z in ((dense, tx), (m, sx)))
        for s, t in zip(sh, th):
            s, t = s.float(), t.float()
            d = 0.5 * (s - t).pow(2).mean(-1) + 1 - F.cosine_similarity(s, t, dim=-1)
            layer += float(((d * k).sum(1) / k.sum(1)).sum()) / len(sh)
        kd += 16 * float(F.kl_div(F.log_softmax(sl / 4, 1), F.log_softmax(tl / 4, 1), reduction="sum", log_target=True))
        n += len(ln)
        flips += int((sl.argmax(1) != tl.argmax(1)).sum())
        right += int((sl.argmax(1) == y).sum())
    return f"layer loss {layer/n:.4f} kd {kd/n:.4f} flips {100*flips/n:.2f}% acc {100*right/n:.2f}% n {n}"


def block_inputs(m, batches):
    """Per batch: input of block 0, attention mask, conv mask, frame mask."""
    out = []
    for w, n, _ in batches:
        box = []
        hook = m.encoder.encoder.layers[0].register_forward_pre_hook(
            lambda _, a, k: box.append((a[0] if a else k["hidden_states"], k["attention_mask"], k["conv_attention_mask"])), with_kwargs=True)
        with amp():
            _, mask = m.frames(w.float().cuda(), n.cuda())
        hook.remove()
        out.append((box[0][0].half(), box[0][1], box[0][2], mask))
    return out


def input_covariances(S, data, stream):
    """Covariance of every output projection's input, and the variance of each block's residual stream."""
    H, var = {}, {}
    for i, l in enumerate(S.encoder.encoder.layers):
        covs, nxt = {n: Cov() for n in NAMES}, []
        sq = mean = count = 0
        for (_, am, cm, mask), h in zip(data, stream):
            h = h.float()
            for n in NAMES:
                y, x = branch(l, n, h, am, cm)
                covs[n].add(x[mask])
                h = h + SCALE[n] * y
            v = h[mask]
            sq += float(v.pow(2).sum())
            mean = mean + v.sum(0).double()
            count += len(v)
            with amp():
                nxt.append(l.final_layer_norm(h).half())
        stream = nxt
        var[i] = sq / count - float((mean / count).pow(2).sum())
        for n in NAMES:
            H[i, n] = covs[n].get(n != "conv").float().cpu()
    return H, var


def margin_sensitivity(S, batches, data):
    """Second moment of d(bona - spoof margin)/d(branch output) per branch, relative to the margin's variance."""
    layers = S.encoder.encoder.layers
    G = {(i, n): torch.zeros(1024, 1024, device="cuda", dtype=torch.float64) for i in range(len(layers)) for n in NAMES}
    box, margins = {}, []

    def keep(key):
        def f(_, x, y):
            if not y.requires_grad:
                y.requires_grad_(True)
            y.retain_grad()
            box[key] = y
        return f

    hooks = [out_proj(l, n).register_forward_hook(keep((i, n))) for i, l in enumerate(layers) for n in NAMES]
    for (w, ln, _), (_, _, _, mask) in zip(batches, data):
        with torch.enable_grad():
            with amp():
                z = S(w.float().cuda(), ln.cuda()).float()
            m = z[:, 1] - z[:, 0]
            m.sum().backward()
        margins.append(m.detach())
        for (i, n), y in box.items():
            g = y.grad.float()
            g = (g.transpose(1, 2) if n == "conv" else g)[mask].double()
            G[i, n] += g.T @ g
        box.clear()
    for h in hooks:
        h.remove()
    margins = torch.cat(margins)
    return {k: g / (len(margins) * float(margins.var())) for k, g in G.items()}


def allocate(S, H, var, G, target):
    """Global allocation: cut the units with the smallest error per parameter -> units kept, square root of the metric."""
    layers = S.encoder.encoder.layers
    feat = task = 0.0
    for (i, n), h in H.items():
        W = out_weight(layers[i], n).double()
        C = W @ h.cuda().double() @ W.T
        feat += float(C.trace()) * SCALE[n] ** 2 / var[i]
        task += float((G[i, n] * C).sum())
    c = feat / task  # both terms get the same total weight
    root, items = {}, []
    for (i, n), h in H.items():
        W = out_weight(layers[i], n)
        units = W.shape[1] // WIDTH[n]
        M = c * G[i, n] + torch.eye(1024, device="cuda", dtype=torch.float64) * SCALE[n] ** 2 / var[i]
        root[i, n] = torch.linalg.cholesky(M).T.float()
        _, errs = obs(h.cuda().double(), root[i, n] @ W.float(), WIDTH[n], max(1, units // 64))
        run = 0
        for k, e in enumerate(errs):
            run = max(run, e / COST[n])
            items.append((run, i, n))
    items.sort(key=lambda z: z[0])
    left = sum(p.numel() for p in S.parameters()) - target
    kept = {(i, n): out_weight(layers[i], n).shape[1] // WIDTH[n] for i, n in H}
    for _, i, n in items:
        if left <= 0:
            break
        kept[i, n] -= 1
        left -= COST[n]
    return kept, root


def cut_branch(sd, i, name, units, total):
    """Drop the pruned units of one branch from the state dict."""
    p = f"encoder.encoder.layers.{i}."
    w = WIDTH[name]
    ix = (units[:, None] * w + torch.arange(w)).flatten().cuda()

    def take(key, dim=0, j=ix):
        sd[p + key] = sd[p + key].index_select(dim, j)

    if name == "heads":
        for q in ("linear_q", "linear_k", "linear_v"):
            take(f"self_attn.{q}.weight")
            take(f"self_attn.{q}.bias")
        take("self_attn.linear_out.weight", 1)
    elif name == "conv":
        take("conv_module.pointwise_conv1.weight", 0, torch.cat([ix, ix + total]))  # GLU: values, gates
        for q in ("depthwise_conv.weight", "depthwise_layer_norm.weight", "depthwise_layer_norm.bias"):
            take(f"conv_module.{q}")
        take("conv_module.pointwise_conv2.weight", 1)
    else:
        take(f"{name}.intermediate_dense.weight")
        take(f"{name}.intermediate_dense.bias")
        take(f"{name}.output_dense.weight", 1)


def prune_blocks(D, S, batches, target):
    t0 = time.time()
    data = block_inputs(D, batches)
    own = [d[0] for d in block_inputs(S, batches)]  # a trained cut model has its own block-0 input
    H, var = input_covariances(S, data, own)
    G = margin_sensitivity(S, batches, data)
    kept, root = allocate(S, H, var, G, target)
    for i in range(len(var)):
        print(i, {n: kept[i, n] for n in NAMES}, flush=True)
    # block by block along the pruned path; every output projection is refitted to the dense residual stream
    sd = dict(S.state_dict())
    dense, pruned = [d[0] for d in data], own
    for i in range(len(var)):
        ld, ls = D.encoder.encoder.layers[i], S.encoder.encoder.layers[i]
        dense, pruned = [h.float() for h in dense], [h.float() for h in pruned]
        for n in NAMES:
            c = Cov()
            for (_, am, cm, mask), h in zip(data, pruned):
                c.add(branch(ls, n, h, am, cm)[1][mask])
            W = out_weight(ls, n)
            total = W.shape[1] // WIDTH[n]
            order, _ = obs(c.get(n != "conv"), root[i, n] @ W.float(), WIDTH[n], kept[i, n])
            cut_branch(sd, i, n, kept_units(order, total), total)
            reshape(S, sd)
            ls = S.encoder.encoder.layers[i]
            # least squares: branch output -> (dense stream after this branch) - (pruned stream before it)
            xx = xy = sx = sy = count = 0
            after = []
            for q, (_, am, cm, mask) in enumerate(data):
                target_h = dense[q] + SCALE[n] * branch(ld, n, dense[q], am, cm)[0]
                after.append(target_h)
                x = branch(ls, n, pruned[q], am, cm)[1][mask].double()
                y = ((target_h - pruned[q]) / SCALE[n])[mask].double()
                xx, xy, sx, sy, count = xx + x.T @ x, xy + x.T @ y, sx + x.sum(0), sy + y.sum(0), count + len(x)
            xx, xy, sx, sy = xx / count, xy / count, sx / count, sy / count
            proj = out_proj(ls, n)
            if n != "conv":  # pointwise_conv2 has no bias
                xx, xy = xx - torch.outer(sx, sx), xy - torch.outer(sx, sy)
            W = torch.linalg.solve(xx + 1e-4 * xx.diagonal().mean() * torch.eye(len(xx), device="cuda", dtype=xx.dtype), xy).T
            proj.weight.copy_(W[:, :, None] if n == "conv" else W)
            if n != "conv":
                proj.bias.copy_(sy - W @ sx)
            sd, dense = dict(S.state_dict()), after
            err = ref = 0
            for q, (_, am, cm, mask) in enumerate(data):
                pruned[q] = pruned[q] + SCALE[n] * branch(ls, n, pruned[q], am, cm)[0]
                g = dense[q][mask]
                err += float((pruned[q][mask] - g).pow(2).sum())
                ref += float((g - g.mean(0)).pow(2).sum())
            print(f"block {i} {n} rel err {err/ref:.4f} {time.time()-t0:.0f}s", flush=True)
        with amp():
            dense = [ld.final_layer_norm(h).half() for h in dense]
            pruned = [ls.final_layer_norm(h).half() for h in pruned]


def prune_head(S, batches):
    pooled = []
    for w, n, _ in batches:
        with amp():
            pooled.append(S.pool(*S.frames(w.float().cuda(), n.cuda())).float())
    x, names = torch.cat(pooled), ("proj.0", "proj.3", "cls.2", "cls.4")
    for j, keep in enumerate(HEAD_WIDTHS):
        L = [S.proj[0], S.proj[3], S.cls[2], S.cls[4]]
        h = F.gelu(L[j](x))  # units to cut
        y = L[j + 1](h)  # what the next layer computes from them
        with torch.enable_grad():
            z = y.detach().requires_grad_()
            q = z
            for l in L[j + 2:]:
                q = l(F.gelu(q))
            (q[:, 1] - q[:, 0]).sum().backward()
        G = z.grad.T @ z.grad / len(z)
        C = torch.cov(y.T)
        M = G / (G * C).sum() + torch.eye(len(G), device="cuda") * 0.3 / C.trace()
        H = torch.cov(h.T).double()
        H += 1e-2 * H.diagonal().mean() * torch.eye(len(H), device="cuda")
        order, _ = obs(H, torch.linalg.cholesky(M).T @ L[j + 1].weight, 1, keep)
        ix = kept_units(order, h.shape[1]).cuda()
        hs = h[:, ix].double()
        mh, my = hs.mean(0), y.double().mean(0)
        A = (hs - mh).T @ (hs - mh)
        A += 1e-2 * A.diagonal().mean() * torch.eye(len(A), device="cuda")
        W = torch.linalg.solve(A, (hs - mh).T @ (y.double() - my)).T
        sd = dict(S.state_dict())
        for p in ("weight", "bias"):
            sd[f"{names[j]}.{p}"] = sd[f"{names[j]}.{p}"][ix]
        sd[f"{names[j+1]}.weight"], sd[f"{names[j+1]}.bias"] = W.float(), (my - W @ mh).float()
        reshape(S, sd)
        x = F.gelu([S.proj[0], S.proj[3], S.cls[2]][j](x))


def main():
    mode, cal, dense, src = sys.argv[1:5]
    out = sys.argv[-1]
    torch.set_grad_enabled(False)
    D = load(dense)
    S = copy.deepcopy(D) if src == dense else load(src)
    batches = torch.load(cal)
    batches, hold = batches[:-20], batches[-20:]
    print("before", agreement(S, D, hold), flush=True)
    if mode == "blocks":
        prune_blocks(D, S, batches, float(sys.argv[5]) * 1e6)
    elif mode == "head":
        prune_head(S, batches)
    else:
        raise SystemExit(__doc__)
    save(S, out)
    print("after ", agreement(S, D, hold), flush=True)


if __name__ == "__main__":
    main()
