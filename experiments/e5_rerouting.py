"""F3: E5b-d heavy rerouting, forward-only, on the subspaces and split saved by F1.

Per seed and site, with the original BF16 fit Pi on the exact F1 test split:

  (b) gate-weight pinning at W4 and W3: pin indices AND gate weights in both runs,
        QBg = W_b weights pinned to the BF16 (indices, gates) of the same intervened run,
        BQg = BF16 weights pinned to the W_b (indices, gates) of the same intervened run;
      the index-only cells QQ and QB are recomputed in the same run for a like-for-like comparison.
  (c) forced heavy flips on BF16 weights: in the intervened run, at layers after the site and positions S2..final,
      the expert at BF16 rank r in {8, 4, 2, 1} is replaced by the rank-(k+1) expert, at the first 1, 2, 4 or all
      downstream layers (index pins at those layers, free routing elsewhere). The source run is unchanged.
      Accuracy per dose: the same swap on the base prompt without intervention.
  (d) selective pinning at W4: rows (layer, token) whose dropped BF16 gate mass exceeds tau in {0.05, 0.1, 0.2}
      are pinned to the BF16 route; the other rows keep the route the free W4 run took (recorded). tau = 0 is QQ
      exactly; pinning every row is QB.

    python e5_rerouting.py --seeds 0 1 2 3 4 --tag final_    -> results/e5bcd_final_seed<s>.json
"""

import argparse
import json
import os
import time

import torch

from e0_checks import run_e0
from qmoe import (
    DEVICE,
    LayerHook,
    Pair,
    Quantizer,
    RouteController,
    batches,
    encode,
    get_source_acts,
    intervened_logits,
    load_model,
    pos_fn_for,
    run_meta,
    two_way_logits,
)
from e6_locate import fixed_sub

OUT = os.path.join(os.path.dirname(__file__), "results")
BS = 32
GATE_BITS = [("W4", 4), ("W3", 3)]
RANKS = [8, 4, 2, 1]
DEPTHS = [1, 2, 4, "all"]
TAUS = [0.05, 0.1, 0.2]


@torch.no_grad()
def run_pairs(model, tok, ctl, test_b, layer, pf, sub, pins_src=None, pins_int=None, record=False):
    """Per pair IIA (or base correctness if sub is None, then only the 'int' run happens on the base prompt).
    pins_*: per batch {layer: idx | (idx, gates)} or None for free routing. record: keep (idx, probs) of both runs."""
    hook = LayerHook(model, layer)
    correct, rec_s, rec_i = [], [], []
    for bi, batch in enumerate(test_b):
        pos = pf(batch[0].base)
        ids_b = encode(tok, [p.base for p in batch])
        hs = None
        if sub is not None:
            ids_s = encode(tok, [p.source for p in batch])
            _begin(ctl, pins_src[bi] if pins_src else None, record)
            hs = get_source_acts(model, hook, ids_s, pos)
            rec_s.append(_end(ctl, record))
        _begin(ctl, pins_int[bi] if pins_int else None, record)
        logits = intervened_logits(model, hook, ids_b, pos, hs, sub) if sub is not None else model(ids_b).logits[:, -1]
        rec_i.append(_end(ctl, record))
        if sub is not None:
            two = two_way_logits(logits.float(), batch, "cf")
        else:
            two = two_way_logits(logits.float(), batch, "base")
        correct += (two[:, 0] > two[:, 1]).tolist()
    return correct, rec_s, rec_i


def _begin(ctl, pins, record):
    if pins is not None:
        ctl.pin(pins, record=record)
    elif record:
        ctl.start_record()


def _end(ctl, record):
    if record:
        return {l: (i.cpu(), p.half().cpu()) for l, (i, p) in ctl.take_records().items()}
    ctl.free()
    return None


def gates_of(idx, probs, renorm):
    g = probs.float().gather(-1, idx)
    return g / g.sum(-1, keepdim=True) if renorm else g


def gate_pins(recs, renorm):
    return [{l: (i, gates_of(i, p, renorm)) for l, (i, p) in r.items()} for r in recs]


def idx_pins(recs):
    return [{l: i for l, (i, _) in r.items()} for r in recs]


def forced_pins(recs, test_b, pf, layer, n_layers, rank, depth, k):
    """BF16 routes of `recs` with the rank-`rank` expert replaced by the rank-(k+1) expert at the
    downstream layers of the dose and positions S2..final; only those layers are pinned."""
    last = n_layers - 1 if depth == "all" else min(layer + depth, n_layers - 1)
    out = []
    for bi, r in enumerate(recs):
        B = len(test_b[bi])
        pos = pf(test_b[bi][0].base)
        pins = {}
        for l in range(layer + 1, last + 1):
            idx, probs = r[l]
            T = idx.shape[0] // B
            new = idx.clone().view(B, T, k)
            alt = torch.topk(probs.float(), k + 1, dim=-1).indices[:, k].view(B, T)
            new[:, pos, rank - 1] = alt[:, pos]
            pins[l] = new.view(B * T, k)
        out.append(pins)
    return out


def dropped_mass(rb, rq):
    """Per row: BF16 gate mass of the BF16 experts missing from the quantized route, over the BF16 top-k mass."""
    idx_b, probs = rb
    pr = probs.float()
    mb = torch.zeros_like(pr, dtype=torch.bool).scatter_(-1, idx_b, True)
    mq = torch.zeros_like(pr, dtype=torch.bool).scatter_(-1, rq, True)
    return (pr * (mb & ~mq)).sum(-1) / (pr * mb).sum(-1)


def selective_pins(rec_b, rec_q, tau):
    out, n_pin, n_all = [], 0, 0
    for rb, rq in zip(rec_b, rec_q):
        pins = {}
        for l in rb:
            heavy = dropped_mass(rb[l], rq[l][0]) > tau
            pins[l] = torch.where(heavy[:, None], rb[l][0], rq[l][0])
            n_pin += int(heavy.sum())
            n_all += heavy.numel()
        out.append(pins)
    return out, n_pin / max(n_all, 1)


def run_seed(model, tok, ctl, quant, seed, args):
    t0 = time.time()
    k = model.config.num_experts_per_tok
    n_layers = model.config.num_hidden_layers
    renorm = bool(getattr(model.config, "norm_topk_prob", False)) or args.model == "granite"
    tag = "" if args.model == "olmoe" else f"{args.model}_"
    saved = torch.load(os.path.join(OUT, f"e4_{tag}{args.tag}subspaces_seed{seed}.pt"), weights_only=False)
    with open(os.path.join(OUT, f"e4_{tag}{args.tag}seed{seed}.json")) as f:
        f1 = json.load(f)
    test_b = list(batches([Pair(**d) for d in saved["split"]["test"]], BS))
    assert [p.template for b in test_b for p in b] == f1["test_templates"], "test order differs from F1"
    res = dict(seed=seed, sites={})
    m = lambda x: sum(x) / len(x)

    st = {}
    quant.restore()
    for key, subs in saved["subspaces"].items():
        layer, pf = int(key[1:].split(":")[0]), pos_fn_for(tok, key.split(":")[1])
        sub = fixed_sub(subs["orig"])
        bb, rs, ri = run_pairs(model, tok, ctl, test_b, layer, pf, sub, record=True)
        acc, _, rbase = run_pairs(model, tok, ctl, test_b, layer, pf, None, record=True)
        same = sum(a == b for a, b in zip(bb, f1["sites"][key]["cells"]["BB"])) / len(bb)
        st[key] = dict(layer=layer, pf=pf, sub=sub, rs=rs, ri=ri, rbase=rbase)
        r = res["sites"][key] = dict(BB=bb, BB_matches_F1=same, acc_BF16=acc, forced={}, gate={}, selective={})
        print(f"seed {seed} {key} I_BB {m(bb):.3f} (identical to F1: {same:.4f}) acc {m(acc):.3f}", flush=True)

        # (c) forced heavy flips, BF16 weights
        for rank in RANKS:
            for depth in DEPTHS:
                name = f"r{rank}_d{depth}"
                iia, _, _ = run_pairs(model, tok, ctl, test_b, layer, pf, sub,
                                      pins_int=forced_pins(ri, test_b, pf, layer, n_layers, rank, depth, k))
                ok, _, _ = run_pairs(model, tok, ctl, test_b, layer, pf, None,
                                     pins_int=forced_pins(rbase, test_b, pf, layer, n_layers, rank, depth, k))
                r["forced"][name] = dict(iia=iia, acc=ok)
                print(f"  forced {name:8s} {key} IIA {m(iia):.3f} acc {m(ok):.3f}", flush=True)

    # (b) gate-weight pinning and (d) selective pinning, quantized weights
    for name, bits in GATE_BITS:
        quant.apply(bits, 128)
        for key, s in st.items():
            r = res["sites"][key]
            layer, pf, sub = s["layer"], s["pf"], s["sub"]
            qq, qs, qi = run_pairs(model, tok, ctl, test_b, layer, pf, sub, record=True)
            qb, _, _ = run_pairs(model, tok, ctl, test_b, layer, pf, sub, idx_pins(s["rs"]), idx_pins(s["ri"]))
            qbg, _, _ = run_pairs(model, tok, ctl, test_b, layer, pf, sub, gate_pins(s["rs"], renorm), gate_pins(s["ri"], renorm))
            r["gate"][name] = dict(QQ=qq, QB=qb, QBg=qbg)
            s[name] = (qs, qi)
            line = f"  {name} {key} QQ {m(qq):.3f} QB {m(qb):.3f} QBg {m(qbg):.3f}"
            if name == "W4":
                for tau in TAUS:
                    ps, fs = selective_pins(s["rs"], qs, tau)
                    pi, fi = selective_pins(s["ri"], qi, tau)
                    sel, _, _ = run_pairs(model, tok, ctl, test_b, layer, pf, sub, ps, pi)
                    r["selective"][str(tau)] = dict(iia=sel, frac_rows_pinned_src=fs, frac_rows_pinned_int=fi)
                    line += f" | tau {tau}: {m(sel):.3f} ({fi:.1%} rows)"
            print(line, flush=True)
    quant.restore()
    for key, s in st.items():
        for name, _ in GATE_BITS:
            qs, qi = s[name]
            bq, _, _ = run_pairs(model, tok, ctl, test_b, s["layer"], s["pf"], s["sub"], idx_pins(qs), idx_pins(qi))
            bqg, _, _ = run_pairs(model, tok, ctl, test_b, s["layer"], s["pf"], s["sub"], gate_pins(qs, renorm), gate_pins(qi, renorm))
            res["sites"][key]["gate"][name].update(BQ=bq, BQg=bqg)
            print(f"  BF16 {key} pinned to {name}: BQ {m(bq):.3f} BQg {m(bqg):.3f}", flush=True)
    res["seconds"] = time.time() - t0
    return res


def main(args):
    tok, model, adapter = load_model(args.model)
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    e0 = run_e0(tok, model, ctl, quant)
    assert e0["passed"], "E0 failed"
    tag = "" if args.model == "olmoe" else f"{args.model}_"
    for seed in args.seeds:
        res = dict(meta=run_meta(args), E0=e0)
        res.update(run_seed(model, tok, ctl, quant, seed, args))
        assert quant.matches_backup(), "weights not restored after the seed"
        with open(os.path.join(OUT, f"e5bcd_{tag}{args.tag}{args.out_tag}seed{seed}.json"), "w") as f:
            json.dump(res, f)
        print(f"seed {seed} done in {res['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="final_")
    ap.add_argument("--model", default="olmoe", help="granite only for smoke tests")
    ap.add_argument("--out_tag", default="")
    main(ap.parse_args())
