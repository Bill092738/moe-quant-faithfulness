"""F5: the remaining E8 controls.

  --part random  DAS on a randomly initialized model of the same configuration (init seeds 0, 1, 2),
                 rank 8, best of K by validation, at the F1 sites. The random model is at chance on IOI, so IIA
                 is computed on all pairs (no both-correct filter); pairs of data seed 0 (same generator and
                 45/10/45 split rule as F1). High IIA here would make the IIA numbers vacuous (Sutter et al., 2025).
  --part w4      the cheap controls on W4 at every F1 site and seed, on the exact F1 split: no intervention,
                 a random rank-8 subspace, and DAS fitted on W4 to shuffled labels (one fit, as on BF16 in F1).

    python e8_controls.py --part random --k 3          -> results/e8_random_init.json
    python e8_controls.py --part w4 --tag final_       -> results/e8_w4_final.json
"""

import argparse
import json
import os
import random
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from e0_checks import run_e0
from qmoe import (
    ADAPTERS,
    DEVICE,
    MODELS,
    Pair,
    Quantizer,
    RouteController,
    Subspace,
    batches,
    eval_iia,
    fit_best_of_k,
    load_model,
    make_ioi_pairs,
    pos_fn_for,
    run_meta,
)

OUT = os.path.join(os.path.dirname(__file__), "results")
BS = 32
SITES = ["8:s2end", "9:s2end", "10:s2end", "11:s2end"]
m = lambda x: sum(x) / len(x)


def random_model(name, init_seed):
    cfg = AutoConfig.from_pretrained(MODELS[name])
    torch.manual_seed(init_seed)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, experts_implementation="eager")
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def part_random(args):
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    pairs = make_ioi_pairs(tok, args.n_pairs, seed=1 + args.data_seed, split="in")
    random.Random(args.data_seed).shuffle(pairs)
    n_tr, n_val = int(0.45 * len(pairs)), int(0.10 * len(pairs))
    train, val, test = pairs[:n_tr], pairs[n_tr : n_tr + n_val], pairs[n_tr + n_val :]
    val_b, test_b = list(batches(val, BS)), list(batches(test, BS))
    res = dict(meta=run_meta(args), n_train=len(train), n_test=len(test), init={})
    for init in args.init_seeds:
        t = time.time()
        model = random_model(args.model, init)
        ctl = RouteController(model, ADAPTERS[args.model]())
        acc, _, _ = eval_iia(model, tok, ctl, test_b, 0, lambda text: -1, None, label="base")
        r = res["init"][str(init)] = dict(acc_base=acc, sites={})
        for site in args.sites:
            layer, posname = int(site.split(":")[0]), site.split(":")[1]
            pf = pos_fn_for(tok, posname)
            seeds = [90_000 + init * 100 + layer * 10 + j for j in range(args.k)]
            sub, val_iia = fit_best_of_k(model, tok, ctl, train, val_b, layer, pf, seeds, rank=args.rank, epochs=args.epochs, bs=BS)
            iia, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, sub)
            none, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, None)
            r["sites"][f"L{layer}:{posname}"] = dict(iia=iia, val=val_iia, no_intervention=none)
            print(f"init {init} L{layer}:{posname} IIA {m(iia):.3f} (val {max(val_iia):.3f}) none {m(none):.3f} "
                  f"base acc {m(acc):.3f}", flush=True)
        r["seconds"] = time.time() - t
        del model, ctl
        torch.cuda.empty_cache()
        with open(os.path.join(OUT, f"e8_random_init{args.out_tag}.json"), "w") as f:
            json.dump(res, f)


def part_w4(args):
    tok, model, adapter = load_model(args.model)
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    e0 = run_e0(tok, model, ctl, quant)
    assert e0["passed"], "E0 failed"
    res = dict(meta=run_meta(args), E0=e0, seeds={})
    quant.apply(4, 128)
    for seed in args.seeds:
        saved = torch.load(os.path.join(OUT, f"e4_{args.tag}subspaces_seed{seed}.pt"), weights_only=False)
        sp = {n: [Pair(**d) for d in v] for n, v in saved["split"].items()}
        val_b, test_b = list(batches(sp["val"], BS)), list(batches(sp["test"], BS))
        # shuffled labels by the same rule as F1 (random one of the base's two names, rng seeded by the seed)
        rng = random.Random(seed)
        shuffled = []
        for p in sp["train"] + sp["val"] + sp["test"]:
            q = type(p)(**vars(p))
            q.cf_label = rng.choice([p.base_label, p.cf_label])
            shuffled.append(q)
        n_tr, n_val = len(sp["train"]), len(sp["val"])
        sh_train, sh_test_b = shuffled[:n_tr], list(batches(shuffled[n_tr + n_val :], BS))
        r = res["seeds"][str(seed)] = {}
        for key in saved["subspaces"]:
            layer, posname = int(key[1:].split(":")[0]), key.split(":")[1]
            pf = pos_fn_for(tok, posname)
            none, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, None)
            torch.manual_seed(20_000 + seed)
            rnd, _, _ = eval_iia(model, tok, ctl, test_b, layer, pf, Subspace(model.config.hidden_size, args.rank).to(DEVICE))
            sh_sub, _ = fit_best_of_k(model, tok, ctl, sh_train, val_b, layer, pf, [70_000 + seed * 100 + layer],
                                      rank=args.rank, epochs=args.epochs, bs=BS)
            sh, _, _ = eval_iia(model, tok, ctl, sh_test_b, layer, pf, sh_sub)
            r[key] = dict(no_intervention=none, random_subspace=rnd, shuffled_labels=sh)
            print(f"W4 seed {seed} {key} none {m(none):.3f} rand {m(rnd):.3f} shuffled {m(sh):.3f}", flush=True)
        with open(os.path.join(OUT, f"e8_w4_{args.tag}{args.out_tag}".rstrip("_") + ".json"), "w") as f:
            json.dump(res, f)
    quant.restore()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["random", "w4"], required=True)
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--sites", nargs="+", default=SITES)
    ap.add_argument("--init_seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--n_pairs", type=int, default=2400)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="final_")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--out_tag", default="")
    main = part_random if ap.parse_known_args()[0].part == "random" else part_w4
    main(ap.parse_args())
