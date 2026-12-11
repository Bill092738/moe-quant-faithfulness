"""E4 + E5a (+ the cheap E8 controls): transfer, re-fit, cross-evaluation, dose-response,
and the 2x2 route-pinning design, per seed, at the sites frozen after E3.

Per seed (new pairs, new split, new DAS initializations) and site:
  E4  (1) fit Pi on BF16, best of K restarts by validation IIA        -> I_BB
      (2) transfer: Pi without re-fitting on W8, W6, W5, W4, W3, W4+R   -> I_QQ per condition
      (3) re-fit Pi' on W4 and W3 (best of K) -> re-fit IIA; an independent best-of-K
          fit Pi2 on BF16 gives the noise floor
      (4) cross-evaluation: Pi' on BF16, Pi2 on BF16; subspace overlaps
      (5) generalization: I_BB and transfer at W4/W3 on held-out templates and names
  E5a 2x2 with intervention-matched, index-only pins at W4 and W3:
      I_QB = W_b pinned to the BF16 routes of the same intervened run,
      I_BQ = BF16 pinned to the W_b routes of the same intervened run
  E7  inputs: per pair, the flip mass Phi at layers after the site and positions S2..final
      (BF16 gate mass of the BF16 experts the quantized run dropped, over the top-k mass,
      summed), the BF16 logit difference and the template
  E8  no intervention, random rank-r subspace, DAS on shuffled labels (on BF16)

Every per-pair outcome is stored as a 0/1 list over the same test pairs in the same order,
which is the input format of stats.py. One JSON per seed: results/e4_seed<s>.json.

    python e4_main.py --sites 7:s2end 9:s2end 11:s2end --seeds 0 1 2
"""

import argparse
import json
import os
import random
import time

import torch

from e0_checks import run_e0
from qmoe import (
    DEVICE,
    Quantizer,
    RouteController,
    Subspace,
    batches,
    encode,
    eval_iia,
    fit_best_of_k,
    fit_seeds,
    load_model,
    make_ioi_pairs,
    pos_fn_for,
    run_meta,
    s2_position,
    subspace_overlap,
)

OUT = os.path.join(os.path.dirname(__file__), "results")
BS = 32
TRANSFER = [("W8", 8, False), ("W6", 6, False), ("W5", 5, False), ("W4", 4, False), ("W3", 3, False), ("W4+R", 4, True)]
FAMILY = ["BF16", "W8", "W6", "W5", "W4", "W3"]  # both-correct filter
PIN_BITS = ["W4", "W3"]  # 2x2 and re-fit


@torch.no_grad()
def behavior(model, tok, pairs):
    """Per pair: both prompts correct (IO over S), and the base prompt's IO-S logit difference."""
    ok, diff = {}, {}
    for batch in batches(pairs, BS):
        lb = model(encode(tok, [p.base for p in batch])).logits[:, -1].float()
        ls = model(encode(tok, [p.source for p in batch])).logits[:, -1].float()
        for p, a, b in zip(batch, lb, ls):
            ok[id(p)] = bool(a[p.base_label] > a[p.base_s_label]) and bool(b[p.source_label] > b[p.source_s_label])
            diff[id(p)] = float(a[p.base_label] - a[p.base_s_label])
    return ok, diff


def flip_mass(bf16_int, q_int, batch_list, layer, s2s, k):
    """Phi per pair: sum over layers > site and positions S2..final of the BF16 gate mass of the
    BF16 experts missing from the quantized run's top-k, over the BF16 top-k mass."""
    phi = []
    for bi, batch in enumerate(batch_list):
        B = len(batch)
        tot = torch.zeros(B)
        for l, (ridx, rp) in bf16_int[bi].items():
            if l <= layer:
                continue
            T = ridx.shape[0] // B
            ridx, rp = ridx.view(B, T, k)[:, s2s[bi]:], rp.float().view(B, T, -1)[:, s2s[bi]:]
            qidx = q_int[bi][l].view(B, T, k)[:, s2s[bi]:]
            n_exp = rp.shape[-1]
            rm = torch.zeros_like(rp, dtype=torch.bool).scatter_(-1, ridx, True)
            qm = torch.zeros_like(rp, dtype=torch.bool).scatter_(-1, qidx, True)
            tot += ((rp * (rm & ~qm)).sum(-1) / (rp * rm).sum(-1)).sum(-1)
        phi += tot.tolist()
    return phi


def idx_only(recs):
    return [{l: (v[0] if isinstance(v, tuple) else v) for l, v in r.items()} for r in recs]


def run_seed(model, tok, ctl, quant, sites, seed, args):
    t0 = time.time()
    k = model.config.num_experts_per_tok
    res = dict(seed=seed, sites={})

    # ---- data: in-distribution and held-out pairs, both-correct over the BF16..W3 family
    pairs = make_ioi_pairs(tok, args.n_pairs, seed=1 + seed, split="in")
    held = make_ioi_pairs(tok, args.n_heldout, seed=1 + seed, split="heldout")
    ok, ok_h, diff = {}, {}, None
    for name, bits, qr in [("BF16", None, False)] + [c for c in TRANSFER]:
        if bits is None:
            quant.restore()
        else:
            quant.apply(bits, 128, quant_router=qr)
        ok[name], d = behavior(model, tok, pairs)
        ok_h[name], _ = behavior(model, tok, held)
        if name == "BF16":
            diff = d
    quant.restore()
    res["acc"] = {c: sum(v.values()) / len(v) for c, v in ok.items()}
    res["acc_heldout"] = {c: sum(v.values()) / len(v) for c, v in ok_h.items()}
    good = [p for p in pairs if all(ok[c][id(p)] for c in FAMILY)]
    good_h = [p for p in held if all(ok_h[c][id(p)] for c in FAMILY)]
    random.Random(seed).shuffle(good)
    n_tr, n_val = int(0.45 * len(good)), int(0.10 * len(good))
    train, val, test = good[:n_tr], good[n_tr : n_tr + n_val], good[n_tr + n_val :]
    val_b, test_b, held_b = list(batches(val, BS)), list(batches(test, BS)), list(batches(good_h, BS))
    test_order = [p for b in test_b for p in b]
    s2s = [s2_position(tok, b[0].base) for b in test_b]
    res["data"] = dict(n_pairs=len(pairs), n_family_correct=len(good), n_train=len(train), n_val=len(val),
                       n_test=len(test), n_heldout=len(held), n_heldout_family_correct=len(good_h))
    res["test_templates"] = [p.template for p in test_order]
    res["test_bf16_logit_diff"] = [diff[id(p)] for p in test_order]
    print(f"seed {seed} data {res['data']} acc {res['acc']}", flush=True)

    # shuffled-label control: the label is a random one of the base's two names
    rng = random.Random(seed)
    shuffled = []
    for p in good:
        q = type(p)(**vars(p))
        q.cf_label = rng.choice([p.base_label, p.cf_label])
        shuffled.append(q)
    sh_train, sh_test_b = shuffled[:n_tr], list(batches(shuffled[n_tr + n_val :], BS))

    fit_kw = dict(rank=args.rank, epochs=args.epochs, bs=BS)
    st = {}

    # ---- BF16 phase
    for layer, posname in sites:
        key = f"L{layer}:{posname}"
        pf = pos_fn_for(tok, posname)
        t = time.time()
        sub, val_orig = fit_best_of_k(model, tok, ctl, train, val_b, layer, pf, fit_seeds(seed, "orig", args.k), **fit_kw)
        bb, src, intr = eval_iia(model, tok, ctl, test_b, layer, pf, sub, record=True, keep_probs=True)
        sub2, val_second = fit_best_of_k(model, tok, ctl, train, val_b, layer, pf, fit_seeds(seed, "bf16_second", args.k), **fit_kw)
        bb2, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, sub2)
        none, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, None)
        torch.manual_seed(10_000 + seed)
        rnd, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, Subspace(model.config.hidden_size, args.rank).to(DEVICE))
        sh_sub, _ = fit_best_of_k(model, tok, ctl, sh_train, val_b, layer, pf, fit_seeds(seed, "shuffled", 1), **fit_kw)
        sh, _, _ = eval_iia(model, tok, ctl, sh_test_b, layer, pf, sh_sub)
        hb, _, _ = eval_iia(model, tok, ctl, held_b, layer, pf, sub)
        st[key] = dict(layer=layer, pf=pf, sub=sub, sub2=sub2, src=src, int=intr)
        res["sites"][key] = dict(
            val_iia_orig=val_orig, val_iia_bf16_second=val_second,
            cells=dict(BB=bb), bf16_second=bb2, overlap_bf16_second=subspace_overlap(sub, sub2),
            control_no_intervention=none, control_random_subspace=rnd, control_shuffled_labels=sh,
            heldout=dict(BB=hb), transfer={}, refit={}, cross={}, phi={},
        )
        m = lambda x: sum(x) / len(x)
        print(f"  {key} I_BB {m(bb):.3f} second {m(bb2):.3f} none {m(none):.3f} rand {m(rnd):.3f} "
              f"shuffled {m(sh):.3f} heldout {m(hb):.3f} ({time.time() - t:.0f}s)", flush=True)

    # ---- quantized phases
    for name, bits, qr in TRANSFER:
        quant.apply(bits, 128, quant_router=qr)
        for key, s in st.items():
            r = res["sites"][key]
            layer, pf = s["layer"], s["pf"]
            pinned = name in PIN_BITS
            qq, qsrc, qint = eval_iia(model, tok, ctl, test_b, layer, pf, s["sub"], record=pinned)
            r["transfer"][name] = qq
            line = f"  {name:5s} {key} transfer {sum(qq) / len(qq):.3f}"
            if pinned:
                r["cells"][f"QQ_{name}"] = qq
                qb, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, s["sub"], pins=(s["src"], idx_only(s["int"])))
                r["cells"][f"QB_{name}"] = qb
                r["phi"][name] = flip_mass(s["int"], qint, test_b, layer, s2s, k)
                refit, val_refit = fit_best_of_k(model, tok, ctl, train, val_b, layer, pf, fit_seeds(seed, f"refit_{name}", args.k), **fit_kw)
                rf, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, refit)
                r["refit"][name] = dict(iia=rf, val=val_refit, overlap_with_orig=subspace_overlap(s["sub"], refit))
                r["heldout"][f"QQ_{name}"], _, _ = eval_iia(model, tok, ctl, held_b, layer, pf, s["sub"])
                s[name] = dict(src=qsrc, int=qint, refit=refit)
                line += f" pinned-to-BF16 {sum(qb) / len(qb):.3f} refit {sum(rf) / len(rf):.3f} mean phi {sum(r['phi'][name]) / len(qq):.2f}"
            print(line, flush=True)
    quant.restore()

    # ---- BF16 weights again: the other 2x2 cell and cross-evaluation
    for key, s in st.items():
        r = res["sites"][key]
        for name in PIN_BITS:
            bq, _, _ = eval_iia(model, tok, ctl, test_b, s["layer"], s["pf"], s["sub"], pins=(s[name]["src"], s[name]["int"]))
            r["cells"][f"BQ_{name}"] = bq
            cr, _, _ = eval_iia(model, tok, ctl, test_b, s["layer"], s["pf"], s[name]["refit"])
            r["cross"][f"refit_{name}_on_BF16"] = cr
            print(f"  {name} {key} BF16 weights + quant routes {sum(bq) / len(bq):.3f}; "
                  f"re-fit on BF16 {sum(cr) / len(cr):.3f}", flush=True)
    # ---- keep every fitted subspace and the exact split, so later experiments (E5b-d, E6, group-size
    # brackets) can evaluate the same Pi without re-fitting. Never fatal: the JSON matters more.
    try:
        R = lambda m: m.lin.weight.detach().float().cpu()
        tag = "" if args.model == "olmoe" else f"{args.model}_"
        torch.save(dict(
            seed=seed, args=vars(args), rank=args.rank,
            subspaces={key: dict(orig=R(s["sub"]), bf16_second=R(s["sub2"]),
                                 **{f"refit_{n}": R(s[n]["refit"]) for n in PIN_BITS})
                       for key, s in st.items()},
            split={n: [dict(vars(p)) for p in lst]
                   for n, lst in [("train", train), ("val", val), ("test", test_order), ("heldout", good_h)]},
        ), os.path.join(OUT, f"e4_{tag}{args.out_tag}subspaces_seed{seed}.pt"))
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: saving subspaces failed: {e!r}", flush=True)
    res["seconds"] = time.time() - t0
    return res


def main(args):
    tok, model, adapter = load_model(args.model)
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    e0 = run_e0(tok, model, ctl, quant)
    assert e0["passed"], "E0 failed"
    sites = [(int(s.split(":")[0]), s.split(":")[1]) for s in args.sites]
    os.makedirs(OUT, exist_ok=True)
    for seed in args.seeds:
        res = dict(meta=run_meta(args), E0=e0)
        res.update(run_seed(model, tok, ctl, quant, sites, seed, args))
        assert quant.matches_backup(), "weights not restored after the seed"
        tag = "" if args.model == "olmoe" else f"{args.model}_"
        with open(os.path.join(OUT, f"e4_{tag}{args.out_tag}seed{seed}.json"), "w") as f:
            json.dump(res, f)
        print(f"seed {seed} done in {res['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=3, help="DAS restarts per fit (plan: 5; preliminary: 3)")
    ap.add_argument("--n_pairs", type=int, default=2400)
    ap.add_argument("--n_heldout", type=int, default=800)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--model", default="olmoe", help="granite only for smoke tests on the worker")
    ap.add_argument("--out_tag", default="", help="prefix for the result file name, e.g. smoke_")
    main(ap.parse_args())
