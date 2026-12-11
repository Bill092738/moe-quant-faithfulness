"""E2: behavioral fidelity on IOI and task screening (forward passes only).

Per condition (BF16, W8, W6, W5, W4, W3, W4+R), on in-distribution and held-out IOI
pairs: two-way accuracy (IO preferred over S) on base and source prompts, the mean
logit difference logit(IO) - logit(S), the KL to BF16 at the final position, and the
share of pairs that survive the both-correct filter over the BF16..W3 family.
Routing on IOI prompts (E1 restricted to the positions DAS intervenes on): per
layer, flip rate and weighted flip at positions S2..final of the base prompts.

Screening criteria (plan, E2): BF16 accuracy >= 90%, W4 flip rate >= 10% at the
candidate layers on IOI positions.

    python e2_behavior.py
"""

import argparse
import json
import os
import time

import torch

from e0_checks import run_e0
from qmoe import Quantizer, RouteController, batches, encode, load_model, make_ioi_pairs, run_meta, s2_position

OUT = os.path.join(os.path.dirname(__file__), "results")
BS = 32
CONDITIONS = [("W8", 8, False), ("W6", 6, False), ("W5", 5, False), ("W4", 4, False), ("W3", 3, False), ("W4+R", 4, True)]
FAMILY = ["BF16", "W8", "W6", "W5", "W4", "W3"]  # the both-correct filter of the main experiments


@torch.no_grad()
def run(model, tok, ctl, pairs):
    """Per prompt (base then source, pair order): IO-S logit diff, final log-probs; base routes at S2..end."""
    out = {"diff_b": [], "diff_s": [], "lp_b": [], "lp_s": [], "idx": [], "probs": []}
    for batch in batches(pairs, BS):
        s2 = s2_position(tok, batch[0].base)
        for which in ("b", "s"):
            ids = encode(tok, [p.base if which == "b" else p.source for p in batch])
            if which == "b":
                ctl.start_record()
            logits = model(ids).logits[:, -1].float()
            io = torch.tensor([p.base_label if which == "b" else p.source_label for p in batch], device=logits.device)
            s = torch.tensor([p.base_s_label if which == "b" else p.source_s_label for p in batch], device=logits.device)
            out["diff_" + which] += (logits.gather(1, io[:, None]) - logits.gather(1, s[:, None]))[:, 0].tolist()
            out["lp_" + which].append(torch.log_softmax(logits, -1).cpu())
            if which == "b":
                B, T = ids.shape
                rec = ctl.take_records()
                out["idx"].append({l: ix.view(B, T, -1)[:, s2:].reshape(-1, ix.shape[-1]).cpu() for l, (ix, _) in rec.items()})
                out["probs"].append({l: pr.view(B, T, -1)[:, s2:].reshape(-1, pr.shape[-1]).cpu() for l, (_, pr) in rec.items()})
    for key in ("lp_b", "lp_s"):
        out[key] = torch.cat(out[key])
    layers = out["idx"][0].keys()
    out["idx"] = {l: torch.cat([d[l] for d in out["idx"]]) for l in layers}
    out["probs"] = {l: torch.cat([d[l] for d in out["probs"]]) for l in layers}
    return out


def order(pairs):
    """Pair order in which run() emits results (batches group pairs by template)."""
    return [p for b in batches(pairs, BS) for p in b]


def kl(ref, q):
    return (ref.exp() * (ref - q)).sum(-1).mean().item()


def summarize(ref, cur, k, n_exp):
    ok_b = [d > 0 for d in cur["diff_b"]]
    ok_s = [d > 0 for d in cur["diff_s"]]
    n = len(ok_b)
    r = dict(
        acc_base=sum(ok_b) / n,
        acc_source=sum(ok_s) / n,
        acc_pair=sum(a and b for a, b in zip(ok_b, ok_s)) / n,
        logit_diff_mean=sum(cur["diff_b"] + cur["diff_s"]) / (2 * n),
        kl_final=(kl(ref["lp_b"], cur["lp_b"]) + kl(ref["lp_s"], cur["lp_s"])) / 2,
        layers=[],
    )
    for l in sorted(ref["idx"]):
        ri, qi, rp = ref["idx"][l], cur["idx"][l], ref["probs"][l]
        rm = torch.zeros(len(ri), n_exp, dtype=torch.bool).scatter_(1, ri, True)
        qm = torch.zeros(len(qi), n_exp, dtype=torch.bool).scatter_(1, qi, True)
        overlap = (rm & qm).sum(1)
        r["layers"].append(dict(
            layer=l,
            flip_rate=(overlap < k).float().mean().item(),
            weighted_flip=((rp * (rm & ~qm)).sum(1) / (rp * rm).sum(1)).mean().item(),
        ))
    return r, [a and b for a, b in zip(ok_b, ok_s)], cur["diff_b"], cur["diff_s"]


def main(args):
    t0 = time.time()
    tok, model, adapter = load_model("olmoe")
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    res = dict(meta=run_meta(args))
    res["E0"] = run_e0(tok, model, ctl, quant)
    assert res["E0"]["passed"], "E0 failed"
    k, n_exp = model.config.num_experts_per_tok, model.config.num_experts
    for split, n in (("in", args.n_in), ("heldout", args.n_heldout)):
        pairs = make_ioi_pairs(tok, n, seed=args.seed, split=split)
        quant.restore()
        ref = run(model, tok, ctl, pairs)
        out = dict(n_pairs=n, conditions={}, per_pair={})
        r, ok, db, ds = summarize(ref, ref, k, n_exp)
        out["conditions"]["BF16"], out["per_pair"]["BF16"] = r, dict(ok=ok, diff_base=db, diff_source=ds)
        for name, bits, qr in CONDITIONS:
            quant.apply(bits, 128, quant_router=qr)
            r, ok, db, ds = summarize(ref, run(model, tok, ctl, pairs), k, n_exp)
            out["conditions"][name], out["per_pair"][name] = r, dict(ok=ok, diff_base=db, diff_source=ds)
            print(f"{split:7s} {name:5s} acc {r['acc_pair']:.3f} logit diff {r['logit_diff_mean']:.2f} "
                  f"KL {r['kl_final']:.4f} max F {max(d['flip_rate'] for d in r['layers']):.3f} ({time.time() - t0:.0f}s)",
                  flush=True)
        quant.restore()
        both = [all(out["per_pair"][c]["ok"][i] for c in FAMILY) for i in range(n)]
        out["both_correct_share_family"] = sum(both) / n
        out["templates"] = [p.template for p in order(pairs)]
        res[split] = out
        print(f"{split}: BF16 acc {out['conditions']['BF16']['acc_pair']:.3f}, "
              f"pairs surviving the BF16..W3 filter {out['both_correct_share_family']:.3f}", flush=True)
    res["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "e2_behavior_olmoe.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_in", type=int, default=1200)
    ap.add_argument("--n_heldout", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
