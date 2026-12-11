"""E3: site selection on BF16 only, before any quantized model is seen by DAS.

Stage A (screen): rank-8 DAS, one restart, `--screen_epochs` epochs, at every layer x
  {S2, final token, S2..final}; validation IIA per site.
Stage B (rank sweep): at the best `--n_candidates` sites of stage A (at most one per
  layer, screening IIA >= `--min_screen`), ranks {1, 2, 4, 8, 16} with the main
  number of epochs; validation IIA per site and rank.
The proposed sites are the stage-B sites with rank-8 validation IIA >= 0.7 (plan, E3).
They are frozen only after review.

Data: its own IOI-gen seed (`--data_seed`, default 100), disjoint from the seeds of the
main experiments (0, 1, 2), so site selection never looks at E4 data. Pairs that BF16
answers wrongly are dropped; the rest is split 45/10/45 into train / validation /
unused, as in the main experiments.

    python e3_sites.py
"""

import argparse
import json
import os
import random
import time

import torch

from e0_checks import run_e0
from qmoe import (
    Quantizer,
    RouteController,
    batches,
    encode,
    eval_iia,
    load_model,
    make_ioi_pairs,
    pos_fn_for,
    run_meta,
    train_das,
)

OUT = os.path.join(os.path.dirname(__file__), "results")
BS = 32
POSITIONS = ["s2", "last", "s2end"]
RANKS = [1, 2, 4, 8, 16]


@torch.no_grad()
def bf16_correct(model, tok, pairs):
    """Pairs whose base and source prompts BF16 both answers correctly (IO over S)."""
    keep = []
    for batch in batches(pairs, BS):
        lb = model(encode(tok, [p.base for p in batch])).logits[:, -1].float()
        ls = model(encode(tok, [p.source for p in batch])).logits[:, -1].float()
        for p, a, b in zip(batch, lb, ls):
            if a[p.base_label] > a[p.base_s_label] and b[p.source_label] > b[p.source_s_label]:
                keep.append(p)
    return keep


def fit_and_eval(model, tok, train, val_batches, layer, posname, rank, epochs, seed):
    pf = pos_fn_for(tok, posname)
    t = time.time()
    sub = train_das(model, tok, train, layer, pf, rank=rank, epochs=epochs, bs=BS, seed=seed)
    c, _, _ = eval_iia(model, tok, None, val_batches, layer, pf, sub)
    return dict(layer=layer, pos=posname, rank=rank, epochs=epochs, seed=seed,
                val_iia=sum(c) / len(c), n_val=len(c), seconds=time.time() - t)


def main(args):
    t0 = time.time()
    tok, model, adapter = load_model("olmoe")
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    res = dict(meta=run_meta(args))
    res["E0"] = run_e0(tok, model, ctl, quant)
    assert res["E0"]["passed"], "E0 failed"
    del quant  # BF16 only from here on

    pairs = make_ioi_pairs(tok, args.n_pairs, seed=args.data_seed, split="in")
    good = bf16_correct(model, tok, pairs)
    random.Random(args.data_seed).shuffle(good)
    n_tr, n_val = int(0.45 * len(good)), int(0.10 * len(good))
    train, val = good[:n_tr], good[n_tr : n_tr + n_val]
    val_batches = list(batches(val, BS))
    res["data"] = dict(seed=args.data_seed, n_pairs=len(pairs), n_bf16_correct=len(good), n_train=len(train), n_val=len(val))
    print("data", res["data"], flush=True)
    path = os.path.join(OUT, "e3_sites_olmoe.json")

    def save():
        res["seconds"] = time.time() - t0
        with open(path, "w") as f:
            json.dump(res, f, indent=1)

    # stage A: screen every layer x position at rank 8
    res["screen"] = []
    for layer in range(model.config.num_hidden_layers):
        for posname in POSITIONS:
            r = fit_and_eval(model, tok, train, val_batches, layer, posname, 8, args.screen_epochs, args.seed)
            res["screen"].append(r)
            print(f"A L{layer:2d} {posname:5s} r8 val IIA {r['val_iia']:.3f} ({r['seconds']:.0f}s)", flush=True)
            save()

    # candidates: best position per layer, then the top layers by screening IIA
    best = {}
    for r in res["screen"]:
        if r["val_iia"] >= args.min_screen and r["val_iia"] > best.get(r["layer"], {"val_iia": -1})["val_iia"]:
            best[r["layer"]] = r
    cands = sorted(best.values(), key=lambda r: -r["val_iia"])[: args.n_candidates]
    res["candidates"] = [dict(layer=r["layer"], pos=r["pos"], screen_iia=r["val_iia"]) for r in cands]
    print("candidates", res["candidates"], flush=True)

    # stage B: rank sweep with the main number of epochs
    res["rank_sweep"] = []
    for c in sorted(cands, key=lambda r: r["layer"]):
        for rank in RANKS:
            r = fit_and_eval(model, tok, train, val_batches, c["layer"], c["pos"], rank, args.epochs, args.seed)
            res["rank_sweep"].append(r)
            print(f"B L{c['layer']:2d} {c['pos']:5s} r{rank:<2d} val IIA {r['val_iia']:.3f} ({r['seconds']:.0f}s)", flush=True)
            save()

    res["proposed"] = [dict(layer=r["layer"], pos=r["pos"], val_iia_rank8=r["val_iia"])
                       for r in res["rank_sweep"] if r["rank"] == 8 and r["val_iia"] >= 0.7]
    print("proposed (rank-8 val IIA >= 0.7)", res["proposed"], flush=True)
    save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pairs", type=int, default=2400)
    ap.add_argument("--data_seed", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="DAS initialization seed")
    ap.add_argument("--screen_epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--min_screen", type=float, default=0.5)
    ap.add_argument("--n_candidates", type=int, default=6)
    main(ap.parse_args())
