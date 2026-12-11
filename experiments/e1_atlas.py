"""E1: route-flip atlas under simulated weight quantization (forward passes only).

On WikiText-2 (test), for every condition and every MoE layer: flip rate F_l, top-k
agreement A_l, weighted flip W_l (BF16 gate mass of the dropped experts over the
top-k mass) and the mean number of experts changed; globally perplexity, next-token
KL to BF16 and top-1 agreement; the flip rate by decile of the BF16 margin between
the k-th and (k+1)-th router logits. Two decompositions:
  * channel: R-only (router alone) vs W4 (everything but the router) vs W4+R
  * local vs inherited: at W4, layers < l pinned to BF16 routes, flip rate at l;
    whatever remains is caused at layer l itself (on a subset of the sequences)
Also W4 pinned to all BF16 routes: the part of the KL that is not routing.

    python e1_atlas.py --model olmoe            (host)
    python e1_atlas.py --model granite          (worker)
"""

import argparse
import json
import os
import time

import torch
from datasets import load_dataset

from e0_checks import run_e0
from qmoe import DEVICE, Quantizer, RouteController, load_model, run_meta

OUT = os.path.join(os.path.dirname(__file__), "results")

# name, bits, quant_router, quant_rest
CONDITIONS = [
    ("W8", 8, False, True),
    ("W6", 6, False, True),
    ("W5", 5, False, True),
    ("W4", 4, False, True),
    ("W3", 3, False, True),
    ("W4+R", 4, True, True),
    ("R-only", 4, True, False),
]


def get_data(tok, n_seq, seq_len):
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    assert ids.numel() >= n_seq * seq_len, "not enough WikiText tokens"
    return ids[: n_seq * seq_len].view(n_seq, seq_len)


@torch.no_grad()
def run(model, ctl, data, keep_probs=False, pins=None, pin_layers=None, ref_lp=None):
    """Routes {layer: indices} (+ probs if keep_probs), one sequence per forward, and either the
    log-probs (fp16, CPU) or, if ref_lp is given, the behavior statistics against ref_lp.

    With ref_lp the statistics are accumulated per sequence and the log-probs of the run are never
    held in full: at 65K tokens x ~50K vocab one fp16 copy is ~6.5 GB, and keeping one per
    condition ran the worker out of RAM (OOM kill at W6, 2026-11-10).
    pins: full-run routes {layer: (indices, ...)}; only layers in pin_layers are pinned
    (all if None), the others route freely and are recorded.
    """
    T = data.shape[1]
    logps, parts, idx, probs = None, [], {}, {}
    for i in range(len(data)):
        if pins is not None:
            layers = pins.keys() if pin_layers is None else pin_layers
            ctl.pin({l: pins[l][i * T : (i + 1) * T].to(DEVICE) for l in layers}, record=True)
        else:
            ctl.start_record()
        lp = torch.log_softmax(model(data[i : i + 1].to(DEVICE)).logits.float(), -1)[0].half().cpu()
        for l, (ix, pr) in ctl.take_records().items():
            idx.setdefault(l, []).append(ix.cpu())
            if keep_probs:
                probs.setdefault(l, []).append(pr.cpu())
        if ref_lp is not None:
            parts.append(_seq_behavior(ref_lp[i], lp, data[i]))
        else:
            if logps is None:  # preallocated: no second copy from torch.stack
                logps = torch.empty(len(data), *lp.shape, dtype=lp.dtype)
            logps[i] = lp
    idx = {l: torch.cat(v) for l, v in idx.items()}
    probs = {l: torch.cat(v) for l, v in probs.items()}
    return (logps if ref_lp is None else _summarize(parts)), idx, probs


def _masks(ref_idx, idx, n_exp):
    n = ref_idx.shape[0]
    rm = torch.zeros(n, n_exp, dtype=torch.bool).scatter_(1, ref_idx, True)
    qm = torch.zeros(n, n_exp, dtype=torch.bool).scatter_(1, idx, True)
    return rm, qm


def _seq_behavior(r, q, ids):
    """Per-token KL(ref || q), NLL of the next token and top-1 agreement for one sequence."""
    r, q = r.float(), q.float()
    return (r.exp() * (r - q)).sum(-1), -q[:-1].gather(-1, ids[1:, None]), (q.argmax(-1) == r.argmax(-1)).float()


def _summarize(parts):
    kl, nll, agree = zip(*parts)
    return dict(
        kl_mean=torch.cat(kl).mean().item(),
        ppl=torch.exp(torch.cat(nll).mean()).item(),
        top1_agree=torch.cat(agree).mean().item(),
    )


def behavior(ref_lp, lp, data):
    return _summarize([_seq_behavior(ref_lp[i], lp[i], data[i]) for i in range(len(data))])


def routing(ref_idx, ref_probs, idx, k, n_exp):
    per_layer = []
    for l in sorted(ref_idx):
        rm, qm = _masks(ref_idx[l], idx[l], n_exp)
        overlap = (rm & qm).sum(1).float()
        rp = ref_probs[l]
        per_layer.append(dict(
            layer=l,
            flip_rate=(overlap < k).float().mean().item(),
            agreement=(overlap / k).mean().item(),
            weighted_flip=((rp * (rm & ~qm)).sum(1) / (rp * rm).sum(1)).mean().item(),
            mean_experts_changed=(k - overlap).mean().item(),
        ))
    return per_layer


def margins(ref_probs, k):
    """BF16 gap between the k-th and (k+1)-th router logits (= log-prob gap), all layers."""
    out = {}
    for l, rp in ref_probs.items():
        srt = rp.sort(-1, descending=True).values
        out[l] = torch.log(srt[:, k - 1]) - torch.log(srt[:, k])
    return out


def margin_curve(margin, ref_idx, idx, k, n_exp, nbins=10):
    m = torch.cat([margin[l] for l in sorted(ref_idx)])
    f = []
    for l in sorted(ref_idx):
        rm, qm = _masks(ref_idx[l], idx[l], n_exp)
        f.append((rm & qm).sum(1) < k)
    f = torch.cat(f).float()
    qs = torch.quantile(m[:: max(1, len(m) // 200000)].float(), torch.linspace(0, 1, nbins + 1))
    curve = []
    for i in range(nbins):
        sel = (m >= qs[i]) & (m <= qs[i + 1])
        curve.append(dict(lo=qs[i].item(), hi=qs[i + 1].item(), flip_rate=f[sel].mean().item(), n=int(sel.sum())))
    return curve


def main(args):
    t0 = time.time()
    tok, model, adapter = load_model(args.model)
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    res = dict(meta=run_meta(args))
    res["E0"] = run_e0(tok, model, ctl, quant)
    assert res["E0"]["passed"], "E0 failed"
    cfg = model.config
    k = cfg.num_experts_per_tok
    n_exp = getattr(cfg, "num_experts", None) or cfg.num_local_experts
    data = get_data(tok, args.n_seq, args.seq_len)
    res.update(model=args.model, n_tokens=data.numel(), k=k, n_experts=n_exp, n_layers=cfg.num_hidden_layers)

    ref_lp, ref_idx, ref_probs = run(model, ctl, data, keep_probs=True)
    res["BF16"] = behavior(ref_lp, ref_lp, data)
    margin = margins(ref_probs, k)
    res["bf16_margin_quantiles"] = {
        str(l): torch.quantile(margin[l].float(), torch.tensor([0.1, 0.5, 0.9])).tolist() for l in sorted(margin)
    }
    print(f"BF16 ppl {res['BF16']['ppl']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    for name, bits, qr, qrest in CONDITIONS:
        quant.apply(bits, 128, quant_router=qr, quant_rest=qrest)
        r, idx, _ = run(model, ctl, data, ref_lp=ref_lp)
        r["layers"] = routing(ref_idx, ref_probs, idx, k, n_exp)
        r["margin_curve"] = margin_curve(margin, ref_idx, idx, k, n_exp)
        res[name] = r
        if name == "W4":
            # all routes pinned to BF16: KL that remains is the non-routing part
            res["W4 pinned to BF16 routes"], _, _ = run(model, ctl, data, pins=ref_idx, ref_lp=ref_lp)
            # local vs inherited flips, on the first n_local sequences
            sub = data[: args.n_local]
            n_tok = sub.numel()
            sub_ref = {l: v[:n_tok] for l, v in ref_idx.items()}
            sub_probs = {l: v[:n_tok] for l, v in ref_probs.items()}
            local = []
            for l in range(cfg.num_hidden_layers):
                _, idx_l, _ = run(model, ctl, sub, pins=sub_ref, pin_layers=list(range(l)), ref_lp=ref_lp)
                local.append(routing({l: sub_ref[l]}, {l: sub_probs[l]}, {l: idx_l[l]}, k, n_exp)[0])
            free = routing(sub_ref, sub_probs, {l: v[:n_tok] for l, v in idx.items()}, k, n_exp)
            res["W4_local_vs_inherited"] = dict(
                n_tokens=n_tok,
                free=[d["flip_rate"] for d in free],
                upstream_pinned=[d["flip_rate"] for d in local],
                free_weighted=[d["weighted_flip"] for d in free],
                upstream_pinned_weighted=[d["weighted_flip"] for d in local],
            )
        mean_f = sum(d["flip_rate"] for d in r["layers"]) / len(r["layers"])
        mean_w = sum(d["weighted_flip"] for d in r["layers"]) / len(r["layers"])
        print(f"{name:7s} ppl {r['ppl']:.3f} KL {r['kl_mean']:.4f} top1 {r['top1_agree']:.3f} "
              f"mean F {mean_f:.3f} mean W {mean_w:.4f} ({time.time() - t0:.0f}s)", flush=True)
    quant.restore()
    res["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"e1_atlas_{args.model}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--n_seq", type=int, default=128)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--n_local", type=int, default=16, help="sequences for the local-vs-inherited decomposition")
    main(ap.parse_args())
