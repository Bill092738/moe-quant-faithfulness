"""F2 + F6 (group sizes): E6 localizing the weight effect, forward-only, on the subspaces saved by F1.

For every seed and site of F1 (results/e4_<tag>subspaces_seed<s>.pt) this re-uses the original BF16 fit Pi
on the exact F1 test split and measures transfer IIA under partial or altered quantization:

  W4        all attention + expert weights, 4 bits, group 128 (reference, recomputed in this run)
  W4-attn   only attention q/k/v/o
  W4-exp    only expert weights
  W4-pre    only layers 0..l (the site layer included): the aligned representation itself is perturbed
  W4-post   only layers l+1..: the representation at the site is exactly BF16, only how later layers read it changes
  N4        rounding error replaced by Gaussian noise with the same per-group RMS (one draw per seed)
  W4-g64    4 bits, group 64   } bracket the W5 -> W4 cliff: bit-width or group size?
  W4-g32    4 bits, group 32   }

Each condition is evaluated free (own routing) and with intervention-matched BF16 routes pinned (index-only, as
in E5a), so routing is held fixed. Per condition: per-pair base/source correctness (for the both-correct filter)
and the mean last-token KL(BF16 || condition) on the test base prompts (for "N4 vs W4 at equal KL").
Sanity check: I_BB recomputed here must match the F1 JSON pair by pair.

    python e6_locate.py --seeds 0 1 2 3 4 --tag final_     -> results/e6_final_seed<s>.json
"""

import argparse
import json
import os
import re
import time

import torch
import torch.nn.functional as F

from e0_checks import run_e0
from qmoe import (
    DEVICE,
    Pair,
    Quantizer,
    RouteController,
    Subspace,
    _fake_quant_rows,
    batches,
    encode,
    eval_iia,
    load_model,
    pos_fn_for,
    run_meta,
)

OUT = os.path.join(os.path.dirname(__file__), "results")
BS = 32
ALL = ("attn", "expert")
# name -> (bits, group, kinds, layer range, noise)
CONDITIONS = {
    "W4": (4, 128, ALL, "all", False),
    "W4-attn": (4, 128, ("attn",), "all", False),
    "W4-exp": (4, 128, ("expert",), "all", False),
    "W4-pre": (4, 128, ALL, "pre", False),
    "W4-post": (4, 128, ALL, "post", False),
    "N4": (4, 128, ALL, "all", True),
    "W4-g64": (4, 64, ALL, "all", False),
    "W4-g32": (4, 32, ALL, "all", False),
}
LAYER_RE = re.compile(r"layers\.(\d+)\.")


@torch.no_grad()
def apply_spec(quant, model, bits, group, kinds, layers=None, noise_gen=None):
    """Like Quantizer.apply, restricted to parameter kinds and layers; optionally Gaussian noise of the
    same per-group RMS as the rounding error instead of the rounding error itself."""
    quant.restore()
    for name, p in model.named_parameters():
        if quant.kind.get(name) not in kinds:
            continue
        if layers is not None and int(LAYER_RE.search(name).group(1)) not in layers:
            continue
        for m in ([p[e] for e in range(p.shape[0])] if p.dim() == 3 else [p]):
            q = _fake_quant_rows(m, bits, group)
            if noise_gen is not None:
                err = (q.float() - m.float()).reshape(-1, group)
                rms = err.pow(2).mean(1, keepdim=True).sqrt()
                noise = torch.randn(err.shape, generator=noise_gen, device=m.device) * rms
                q = (m.float() + noise.reshape(m.shape)).to(m.dtype)
            m.copy_(q)
    quant.state = "custom"


@torch.no_grad()
def behavior_and_logp(model, tok, test_b):
    """Per pair: base and source prompts both correct; and the base prompts' last-token log-probs (CPU, fp16)."""
    ok, logp = [], []
    for batch in test_b:
        lb = model(encode(tok, [p.base for p in batch])).logits[:, -1].float()
        ls = model(encode(tok, [p.source for p in batch])).logits[:, -1].float()
        for p, a, b in zip(batch, lb, ls):
            ok.append(bool(a[p.base_label] > a[p.base_s_label]) and bool(b[p.source_label] > b[p.source_s_label]))
        logp.append(F.log_softmax(lb, -1).half().cpu())
    return ok, logp


def mean_kl(ref, cur):
    tot, n = 0.0, 0
    for a, b in zip(ref, cur):
        a, b = a.float().to(DEVICE), b.float().to(DEVICE)
        tot += (a.exp() * (a - b)).sum(-1).sum().item()
        n += a.shape[0]
    return tot / n


def fixed_sub(R):
    sub = Subspace(R.shape[1], R.shape[0]).to(DEVICE)
    with torch.no_grad():
        sub.lin.weight = R.to(DEVICE)
    assert torch.allclose(sub.lin.weight.float(), R.to(DEVICE), atol=1e-4), "subspace did not reload"
    return sub


def run_seed(model, tok, ctl, quant, seed, args, n_layers):
    t0 = time.time()
    tag = "" if args.model == "olmoe" else f"{args.model}_"
    saved = torch.load(os.path.join(OUT, f"e4_{tag}{args.tag}subspaces_seed{seed}.pt"), weights_only=False)
    with open(os.path.join(OUT, f"e4_{tag}{args.tag}seed{seed}.json")) as f:
        f1 = json.load(f)
    test = [Pair(**d) for d in saved["split"]["test"]]
    test_b = list(batches(test, BS))
    assert [p.template for b in test_b for p in b] == f1["test_templates"], "test order differs from F1"
    res = dict(seed=seed, n_test=len(test), sites={}, kl={}, ok={})

    quant.restore()
    ok_bf16, logp_bf16 = behavior_and_logp(model, tok, test_b)
    res["ok"]["BF16"] = ok_bf16
    st = {}
    for key, subs in saved["subspaces"].items():
        layer, posname = int(key[1:].split(":")[0]), key.split(":")[1]
        pf = pos_fn_for(tok, posname)
        sub = fixed_sub(subs["orig"])
        bb, src, intr = eval_iia(model, tok, ctl, test_b, layer, pf, sub, record=True)
        same = sum(a == b for a, b in zip(bb, f1["sites"][key]["cells"]["BB"])) / len(bb)
        st[key] = dict(layer=layer, pf=pf, sub=sub, pins=(src, intr))
        res["sites"][key] = dict(BB=bb, BB_matches_F1=same, cond={})
        print(f"seed {seed} {key} I_BB {sum(bb) / len(bb):.3f} (pairs identical to F1: {same:.4f})", flush=True)

    def evaluate(name, keys):
        ok, logp = behavior_and_logp(model, tok, test_b)
        kl = mean_kl(logp_bf16, logp)
        for key in keys:
            s = st[key]
            free, _, _ = eval_iia(model, tok, ctl, test_b, s["layer"], s["pf"], s["sub"])
            pin, _, _ = eval_iia(model, tok, ctl, test_b, s["layer"], s["pf"], s["sub"], pins=s["pins"])
            res["sites"][key]["cond"][name] = dict(transfer=free, pinned=pin, ok=ok, kl=kl)
            print(f"  {name:8s} {key} transfer {sum(free) / len(free):.3f} pinned {sum(pin) / len(pin):.3f} "
                  f"acc {sum(ok) / len(ok):.3f} KL {kl:.4f}", flush=True)
        return ok, kl

    for name in args.conditions:
        bits, group, kinds, rng, noise = CONDITIONS[name]
        gen = None
        if noise:
            gen = torch.Generator(device=DEVICE).manual_seed(50_000 + seed)
        if rng == "all":
            apply_spec(quant, model, bits, group, kinds, None, gen)
            res["ok"][name], res["kl"][name] = evaluate(name, list(st))
        else:  # depends on the site layer
            res["kl"][name], res["ok"][name] = {}, {}
            for key, s in st.items():
                layers = set(range(0, s["layer"] + 1)) if rng == "pre" else set(range(s["layer"] + 1, n_layers))
                apply_spec(quant, model, bits, group, kinds, layers, gen)
                res["ok"][name][key], res["kl"][name][key] = evaluate(name, [key])
    quant.restore()
    res["seconds"] = time.time() - t0
    return res


def main(args):
    tok, model, adapter = load_model(args.model)
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    e0 = run_e0(tok, model, ctl, quant)
    assert e0["passed"], "E0 failed"
    os.makedirs(OUT, exist_ok=True)
    tag = "" if args.model == "olmoe" else f"{args.model}_"
    for seed in args.seeds:
        res = dict(meta=run_meta(args), E0=e0)
        res.update(run_seed(model, tok, ctl, quant, seed, args, model.config.num_hidden_layers))
        assert quant.matches_backup(), "weights not restored after the seed"
        with open(os.path.join(OUT, f"e6_{tag}{args.tag}{args.out_tag}seed{seed}.json"), "w") as f:
            json.dump(res, f)
        print(f"seed {seed} done in {res['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="final_", help="F1 result prefix to read, e.g. final_")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--model", default="olmoe", help="granite only for smoke tests")
    ap.add_argument("--out_tag", default="")
    main(ap.parse_args())
