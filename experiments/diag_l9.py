"""Diagnostic for the L9 anomaly of E5c: removing the top-1 expert downstream of L9 RAISES IIA.

Forward-only, BF16, on the F1 subspaces and test split. Per site and seed, the rank-1 expert is replaced by the
rank-(k+1) expert (as in E5c; with norm_topk_prob = false this nearly removes the top-1 expert's output) at ONE
downstream layer m (site+1 .. site+4) or at all downstream layers, positions S2..final. Recorded per pair:

  LD_base : logit(IO) - logit(S) on the base prompt without intervention, same swap (from the base run's routes)
  LD_int  : the same on the intervened run (swap from the intervened run's routes); IIA = LD_int < 0
  shift   : LD_base - LD_int, how far the intervention moves the output toward S

and per downstream layer l the retention of the written value in the site's subspace coordinates,
  ret_l = <R(h_l^int - h_l^base), R(h_site^src - h_site^base)> / |R(h_site^src - h_site^base)|^2
(ratio of sums over pairs and positions; 1 = the downstream layers leave the written coordinates as they are).

Explanation 1 (margin): the swap lowers LD_base, the shift stays, so IIA rises without the intervention working
better. Explanation 2 (repair): the top-1 expert at m writes the base value back into the subspace; removing it
raises ret_l for l >= m and the shift.

    python diag_l9.py --seeds 0 1 2 3 4     -> results/diag_l9_seed<s>.json
"""

import argparse
import collections
import json
import os
import time

import torch

from e5_rerouting import forced_pins
from e6_locate import fixed_sub
from qmoe import (
    LayerHook,
    Pair,
    RouteController,
    batches,
    encode,
    load_model,
    pos_fn_for,
    run_meta,
)

OUT = os.path.join(os.path.dirname(__file__), "results")
BS = 32


def take(ctl):
    return {l: (i, p) for l, (i, p) in ctl.take_records().items()}


@torch.no_grad()
def forward(model, ctl, ids, pins, hooks, pos, write=None, record=False):
    """One forward. pins: {layer: idx} or None. hooks: {layer: LayerHook} captured at pos.
    write: (hook, fn) to overwrite the site residual. Returns logits[:, -1], captures, records."""
    if pins:
        ctl.pin(pins, record=record)
    elif record:
        ctl.start_record()
    stores = {}
    try:
        if write is not None:
            write[0].intervene(pos, write[1])
        for l, h in hooks.items():
            stores[l] = h.capture(pos)
        logits = model(ids).logits[:, -1].float()
    finally:
        for h in hooks.values():
            h.remove()
        if write is not None:
            write[0].remove()
    rec = take(ctl) if record else (ctl.free() or None)
    return logits, {l: s["h"].float() for l, s in stores.items()}, rec


def ld(logits, batch):
    io = torch.tensor([p.base_label for p in batch], device=logits.device)
    s = torch.tensor([p.base_s_label for p in batch], device=logits.device)
    return (logits.gather(-1, io[:, None]) - logits.gather(-1, s[:, None]))[:, 0]


def run_seed(model, tok, ctl, seed, args):
    t0 = time.time()
    k, n_layers = model.config.num_experts_per_tok, model.config.num_hidden_layers
    saved = torch.load(os.path.join(OUT, f"e4_{args.tag}subspaces_seed{seed}.pt"), weights_only=False)
    test_b = list(batches([Pair(**d) for d in saved["split"]["test"]], BS))
    res = dict(seed=seed, sites={})
    for key, subs in saved["subspaces"].items():
        site, pf = int(key[1:].split(":")[0]), pos_fn_for(tok, key.split(":")[1])
        sub = fixed_sub(subs["orig"])
        R = sub.lin.weight.detach().float()
        conds = ["none"] + [f"m{m}" for m in range(site + 1, min(site + 4, n_layers - 1) + 1)] + ["all"]
        later = list(range(site + 1, n_layers))
        hooks = {l: LayerHook(model, l) for l in [site] + later}
        site_hook = LayerHook(model, site)
        acc = {c: dict(ld_base=[], ld_int=[], num={l: 0.0 for l in later}, den=0.0) for c in conds}
        top1 = {m: collections.Counter() for m in later[:4]}
        top1_mass = {m: [] for m in later[:4]}
        for batch in test_b:
            pos = pf(batch[0].base)
            ids_b = encode(tok, [p.base for p in batch])
            ids_s = encode(tok, [p.source for p in batch])
            _, cs, _ = forward(model, ctl, ids_s, None, {site: hooks[site]}, pos)
            hs = cs[site]
            write = (site_hook, lambda hb: sub(hb, hs.to(hb.dtype)))
            lb0, cb0, rbase = forward(model, ctl, ids_b, None, hooks, pos, record=True)
            li0, ci0, rint = forward(model, ctl, ids_b, None, hooks, pos, write=write, record=True)
            target = (hs - cb0[site]) @ R.T  # (B, P, r): what the intervention writes, site coordinates
            den = (target * target).sum().item()
            B = len(batch)
            for m in top1:
                idx, probs = rint[m]
                T = idx.shape[0] // B
                t1 = idx.view(B, T, k)[:, pos, 0]
                top1[m].update(t1.flatten().tolist())
                top1_mass[m].append(probs.float().view(B, T, -1)[:, pos].max(-1).values.mean().item())
            for c in conds:
                if c == "none":
                    lb, li, cb, ci = lb0, li0, cb0, ci0
                else:
                    lo, dep = (int(c[1:]) - 1, 1) if c != "all" else (site, "all")
                    pb = forced_pins([rbase], [batch], pf, lo, n_layers, 1, dep, k)[0]
                    pi = forced_pins([rint], [batch], pf, lo, n_layers, 1, dep, k)[0]
                    lb, cb, _ = forward(model, ctl, ids_b, pb, hooks, pos)
                    li, ci, _ = forward(model, ctl, ids_b, pi, hooks, pos, write=write)
                a = acc[c]
                a["ld_base"] += ld(lb, batch).tolist()
                a["ld_int"] += ld(li, batch).tolist()
                a["den"] += den
                for l in later:
                    a["num"][l] += (((ci[l] - cb[l]) @ R.T) * target).sum().item()
        out = res["sites"][key] = dict(conds={}, top1={}, top1_mass={})
        for c in conds:
            a = acc[c]
            base, intv = torch.tensor(a["ld_base"]), torch.tensor(a["ld_int"])
            out["conds"][c] = dict(ld_base=a["ld_base"], ld_int=a["ld_int"],
                                   retention={str(l): a["num"][l] / a["den"] for l in later})
            print(f"seed {seed} {key} {c:5s} IIA {(intv < 0).float().mean():.3f} LD_base {base.mean():6.2f} "
                  f"shift {(base - intv).mean():6.2f} ret[{later[0]}..] "
                  + " ".join(f"{a['num'][l] / a['den']:.2f}" for l in later[:5]) + f" final {a['num'][later[-1]] / a['den']:.2f}",
                  flush=True)
        for m in top1:
            n = sum(top1[m].values())
            out["top1"][str(m)] = [(e, c / n) for e, c in top1[m].most_common(5)]
            out["top1_mass"][str(m)] = sum(top1_mass[m]) / len(top1_mass[m])
            print(f"  top-1 at layer {m}: " + ", ".join(f"E{e} {c / n:.0%}" for e, c in top1[m].most_common(3))
                  + f" | mean top-1 gate {out['top1_mass'][str(m)]:.3f}", flush=True)
    res["seconds"] = time.time() - t0
    with open(os.path.join(OUT, f"diag_l9_seed{seed}.json"), "w") as f:
        json.dump(res, f)
    print(f"seed {seed} done in {res['seconds'] / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="final_")
    args = ap.parse_args()
    tok, model, adapter = load_model("olmoe")
    ctl = RouteController(model, adapter)
    print(json.dumps(run_meta(args)), flush=True)
    for s in args.seeds:
        run_seed(model, tok, ctl, s, args)


if __name__ == "__main__":
    main()
