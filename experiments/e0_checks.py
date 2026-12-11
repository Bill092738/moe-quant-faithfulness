"""E0: infrastructure checks. Every check must hold with exact equality.

  (i)   self-pinning: BF16 and W4, pinned to their own recorded routes, reproduce
        their logits exactly (WikiText and IOI prompts); as a negative control,
        pinning to shifted expert ids must change the logits
  (ii)  reversibility: after several quantize calls and a restore, every
        quantizable weight is bit-identical to the BF16 checkpoint
  (iii) identity interchange: with source = base, the intervened logits equal the
        clean logits
  (iv)  replay: the routes recorded in an intervened run (source != base), replayed
        as pins, reproduce that run exactly

Experiment scripts call run_e0() at start-up; run directly to log the result:
    python e0_checks.py --model olmoe
"""

import argparse
import json
import os

import torch
from datasets import load_dataset

from qmoe import (
    DEVICE,
    LayerHook,
    Quantizer,
    RouteController,
    Subspace,
    batches,
    encode,
    load_model,
    make_ioi_pairs,
    pos_fn_for,
)

OUT = os.path.join(os.path.dirname(__file__), "results")


@torch.no_grad()
def _logits(model, ctl, ids, pins=None, record=False):
    if pins is not None:
        ctl.pin(pins)
    elif record:
        ctl.start_record()
    out = model(ids).logits.float()
    if pins is not None:
        ctl.free()
        return out, None
    if record:
        return out, {l: idx for l, (idx, _) in ctl.take_records().items()}
    return out, None


def _max_diff(a, b):
    return (a - b).abs().max().item()


@torch.no_grad()
def _intervened(model, ctl, hook, ids_b, ids_s, pos, sub, pins=None, record=False):
    """Source run then intervened base run; pins/records cover both runs."""
    routes = []
    store = None
    for run, ids in (("src", ids_s), ("int", ids_b)):
        if pins is not None:
            ctl.pin(pins[len(routes)])
        elif record:
            ctl.start_record()
        if run == "src":
            store = hook.capture(pos)
            model(ids)
            hook.remove()
            hs = store["h"]
        else:
            hook.intervene(pos, lambda hb: sub(hb, hs))
            out = model(ids).logits.float()
            hook.remove()
        if pins is not None:
            ctl.free()
            routes.append(None)
        elif record:
            routes.append({l: idx for l, (idx, _) in ctl.take_records().items()})
    return out, routes


def run_e0(tok, model, ctl, quant, n_text=2, text_len=256, layer=None, verbose=True):
    res = {}
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"][:400])
    wiki = tok(text, return_tensors="pt").input_ids[0][: n_text * text_len].view(n_text, text_len).to(DEVICE)
    ioi = list(batches(make_ioi_pairs(tok, 64, seed=99), 16))[:2]

    # (i) self-pinning, BF16 and W4
    for cond in ("BF16", "W4"):
        if cond == "W4":
            quant.apply(4)
        diffs = []
        inputs = [wiki] + [encode(tok, [p.base for p in b]) for b in ioi]
        for ids in inputs:
            ref, routes = _logits(model, ctl, ids, record=True)
            again, _ = _logits(model, ctl, ids, pins=routes)
            diffs.append(_max_diff(ref, again))
        res[f"self_pin_{cond}_max_abs_diff"] = max(diffs)
    quant.restore()
    # negative control: pins must act, so pinning to shifted expert ids must change the output
    ref, routes = _logits(model, ctl, wiki, record=True)
    n_exp = model.config.num_local_experts if hasattr(model.config, "num_local_experts") else model.config.num_experts
    wrong, _ = _logits(model, ctl, wiki, pins={l: (idx + 1) % n_exp for l, idx in routes.items()})
    res["wrong_pin_max_abs_diff"] = _max_diff(ref, wrong)

    # (ii) reversibility
    quant.apply(4)
    quant.apply(3, quant_router=True)
    quant.apply(4, quant_router=True, quant_rest=False)
    quant.restore()
    res["reversible_bit_identical"] = quant.matches_backup()

    # (iii) identity interchange and (iv) replay, at a middle layer, S2..end positions
    layer = model.config.num_hidden_layers // 2 - 1 if layer is None else layer
    pf = pos_fn_for(tok, "s2end")
    hook = LayerHook(model, layer)
    torch.manual_seed(0)
    sub = Subspace(model.config.hidden_size, 8).to(DEVICE)
    id_diffs, replay_diffs = [], []
    for b in ioi:
        pos = pf(b[0].base)
        ids_b, ids_s = encode(tok, [p.base for p in b]), encode(tok, [p.source for p in b])
        clean, _ = _logits(model, ctl, ids_b)
        same, _ = _intervened(model, ctl, hook, ids_b, ids_b, pos, sub)
        id_diffs.append(_max_diff(clean, same))
        out, routes = _intervened(model, ctl, hook, ids_b, ids_s, pos, sub, record=True)
        replay, _ = _intervened(model, ctl, hook, ids_b, ids_s, pos, sub, pins=routes)
        replay_diffs.append(_max_diff(out, replay))
    res["identity_interchange_max_abs_diff"] = max(id_diffs)
    res["replay_max_abs_diff"] = max(replay_diffs)
    res["layer"] = layer

    res["passed"] = (
        res["self_pin_BF16_max_abs_diff"] == 0
        and res["self_pin_W4_max_abs_diff"] == 0
        and res["wrong_pin_max_abs_diff"] > 0
        and res["reversible_bit_identical"]
        and res["identity_interchange_max_abs_diff"] == 0
        and res["replay_max_abs_diff"] == 0
    )
    if verbose:
        print("E0", json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    args = ap.parse_args()
    tok, model, adapter = load_model(args.model)
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    res = run_e0(tok, model, ctl, quant)
    res["model"] = args.model
    res["n_quantizable_tensors"] = {k: sum(v == k for v in quant.kind.values()) for k in ("attn", "expert", "router")}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"e0_{args.model}.json"), "w") as f:
        json.dump(res, f, indent=1)
    raise SystemExit(0 if res["passed"] else 1)
