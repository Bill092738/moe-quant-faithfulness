"""Auxiliary models (Granite; Phi-tiny-MoE for F7), forward-only: IOI screening and route flips at IOI positions.

Not part of the main analysis. The hypothesis tests use OLMoE only; this is the
cross-architecture side check motivated by one concern (does the "accuracy kept,
routes flipped" regime also hold under a router that renormalizes over its top-k?).
No DAS on Granite: only 39 names are single tokens under its tokenizer.

For BF16 and every E1 condition, on the base and source prompts of IOI-gen
(in-distribution and held-out splits):
  * behavior at the final position: two-way accuracy (IO vs S), mean logit difference
    logit(IO) - logit(S), KL to BF16, top-1 agreement with BF16
  * routes: per-layer flip rate F and weighted flip W over positions S2..final, and F
    at the final position alone
  * silent flips: among prompts answered correctly by both BF16 and the condition,
    the share with at least one flipped layer at the final position
  * the E2 screening criteria (BF16 accuracy >= 90%, W4 flip rate >= 10% on IOI
    positions), reported only

    python aux_granite_ioi.py                 run (GPU), then write the report
    python aux_granite_ioi.py --report_only   rewrite report and figure from the JSON

Writes results/aux_granite_ioi.json, results/aux_granite_ioi.md, figures/aux_granite_ioi.{pdf,png}.
"""

import argparse
import json
import os
import time

import torch

from e0_checks import run_e0
from e1_atlas import CONDITIONS
from qmoe import DEVICE, Quantizer, RouteController, load_model, make_ioi_pairs, name_split, run_meta, s2_position

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "figures")
NAME = "aux_granite_ioi"  # set per model in __main__ (aux_<model>_ioi)
DISPLAY = {"granite": "Granite-3.1-1B-A400M", "phitiny": "Phi-tiny-MoE (3.8B, top-2 of 16, sparsemixer)"}
SHOW = "Granite"


def prompts(tok, n_in, n_held, seed):
    """Base and source prompts of IOI-gen pairs, grouped by (split, template) so batches need no padding."""
    groups = {}
    for split, n in (("in", n_in), ("heldout", n_held)):
        for p in make_ioi_pairs(tok, n, seed=seed, split=split):
            for text, io, s in ((p.base, p.base_label, p.base_s_label), (p.source, p.source_label, p.source_s_label)):
                groups.setdefault((split, p.template), []).append(dict(text=text, io=io, s=s, split=split,
                                                                         template=p.template))
    return [g for _, g in sorted(groups.items())]


def batched(groups, bs):
    for g in groups:
        for i in range(0, len(g), bs):
            yield g[i : i + bs]


@torch.no_grad()
def run(model, tok, ctl, groups, bs, k):
    """Per prompt: logit difference, final-position log-probs (fp16, CPU) and routes at S2..final."""
    ld, lp, routes, probs = [], [], {}, {}
    for b in batched(groups, bs):
        ids = tok([p["text"] for p in b], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        B, T = ids.shape
        s2 = s2_position(tok, b[0]["text"])
        assert all(s2_position(tok, p["text"]) == s2 for p in b)
        ctl.start_record()
        logits = model(ids).logits[:, -1].float()
        rec = ctl.take_records()
        io = torch.tensor([p["io"] for p in b], device=DEVICE)
        s = torch.tensor([p["s"] for p in b], device=DEVICE)
        ld.append((logits.gather(1, io[:, None]) - logits.gather(1, s[:, None]))[:, 0].cpu())
        lp.append(torch.log_softmax(logits, -1).half().cpu())
        for l, (ix, pr) in rec.items():
            assert ix.numel() == B * T * k
            # positions S2..final; ragged across templates, so keep a list per batch
            routes.setdefault(l, []).append(ix.reshape(B, T, k)[:, s2:].cpu())
            probs.setdefault(l, []).append(pr.reshape(B, T, -1)[:, s2:].float().cpu())
    return torch.cat(ld), torch.cat(lp), routes, probs


def compare(ref, cur, k, n_exp):
    """Behavior vs BF16 and per-layer flip statistics at IOI positions."""
    ld_r, lp_r, rt_r, pr_r = ref
    ld, lp, rt, _ = cur
    r, q = lp_r.float(), lp.float()
    correct, correct_r = ld > 0, ld_r > 0
    out = dict(
        acc=correct.float().mean().item(),
        logit_diff=ld.mean().item(),
        kl_final=(r.exp() * (r - q)).sum(-1).mean().item(),
        top1_agree=(q.argmax(-1) == r.argmax(-1)).float().mean().item(),
    )
    layers, flip_final_any = [], torch.zeros(len(ld), dtype=torch.bool)
    for l in sorted(rt_r):
        f_all, w_all, f_last = [], [], []
        for a, c, p in zip(rt_r[l], rt[l], pr_r[l]):  # one batch: [B, P, k], P = positions S2..final
            rm = torch.zeros(*a.shape[:2], n_exp, dtype=torch.bool).scatter_(-1, a, True)
            qm = torch.zeros(*c.shape[:2], n_exp, dtype=torch.bool).scatter_(-1, c, True)
            flip = (rm & qm).sum(-1) < k
            f_all.append(flip.flatten().float())
            w_all.append(((p * (rm & ~qm)).sum(-1) / (p * rm).sum(-1)).flatten())
            f_last.append(flip[:, -1])
        f_last = torch.cat(f_last)
        flip_final_any |= f_last
        layers.append(dict(layer=l, flip_rate_s2end=torch.cat(f_all).mean().item(),
                           weighted_flip_s2end=torch.cat(w_all).mean().item(),
                           flip_rate_final=f_last.float().mean().item()))
    out["layers"] = layers
    both = correct & correct_r
    out["n_both_correct"] = int(both.sum())
    out["silent_flip_share"] = flip_final_any[both].float().mean().item() if both.any() else None
    return out


def by_split(meta, mask_fn, ld):
    sel = torch.tensor([mask_fn(m) for m in meta])
    return (ld[sel] > 0).float().mean().item()


def main(args):
    t0 = time.time()
    tok, model, adapter = load_model(args.model)
    ctl = RouteController(model, adapter)
    quant = Quantizer(model, adapter)
    res = dict(meta=run_meta(args), role="auxiliary model, forward-only; not used in hypothesis tests")
    res["E0"] = run_e0(tok, model, ctl, quant)
    assert res["E0"]["passed"], "E0 failed"
    cfg = model.config
    k = cfg.num_experts_per_tok
    n_exp = getattr(cfg, "num_experts", None) or cfg.num_local_experts
    in_names, held_names = name_split(tok)
    groups = prompts(tok, args.n_in, args.n_held, args.seed)
    meta = [p for b in batched(groups, args.bs) for p in b]
    res.update(model=args.model, k=k, n_experts=n_exp, n_layers=cfg.num_hidden_layers,
               n_names_in=len(in_names), n_names_heldout=len(held_names), n_prompts=len(meta),
               n_prompts_in=sum(p["split"] == "in" for p in meta))

    ref = run(model, tok, ctl, groups, args.bs, k)
    res["BF16"] = dict(acc=(ref[0] > 0).float().mean().item(), logit_diff=ref[0].mean().item(),
                       acc_in=by_split(meta, lambda m: m["split"] == "in", ref[0]),
                       acc_heldout=by_split(meta, lambda m: m["split"] == "heldout", ref[0]))
    print(f"BF16    acc {res['BF16']['acc']:.3f} ld {res['BF16']['logit_diff']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    for name, bits, qr, qrest in CONDITIONS:
        quant.apply(bits, 128, quant_router=qr, quant_rest=qrest)
        cur = run(model, tok, ctl, groups, args.bs, k)
        r = compare(ref, cur, k, n_exp)
        r["acc_in"] = by_split(meta, lambda m: m["split"] == "in", cur[0])
        r["acc_heldout"] = by_split(meta, lambda m: m["split"] == "heldout", cur[0])
        res[name] = r
        F = [d["flip_rate_s2end"] for d in r["layers"]]
        print(f"{name:7s} acc {r['acc']:.3f} ld {r['logit_diff']:.2f} KL {r['kl_final']:.4f} mean F(S2..end) "
              f"{sum(F) / len(F):.3f} silent {r['silent_flip_share']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    quant.restore()
    F4 = [d["flip_rate_s2end"] for d in res["W4"]["layers"]]
    res["screening"] = dict(bf16_acc_ge_0_9=res["BF16"]["acc"] >= 0.9, w4_mean_flip_s2end=sum(F4) / len(F4),
                            w4_max_flip_s2end=max(F4), w4_flip_ge_0_1=max(F4) >= 0.1)
    res["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{NAME}.json"), "w") as f:
        json.dump(res, f, indent=1)
    report(res)


# --------------------------------------------------------------------------- report

COND_ORDER = ["W8", "W6", "W5", "W4", "W3", "W4+R", "R-only"]


def report(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyze_e1 import BLUE, INK, ORANGE, VIOLET, YELLOW, DOSE  # same style as the E1 figure

    m = res["meta"]
    mean = lambda r, key: sum(d[key] for d in r["layers"]) / len(r["layers"])
    out = [f"# Auxiliary model ({SHOW}), forward-only: IOI screening and IOI-position route flips", "",
           "Not part of the main analysis; the hypothesis tests use OLMoE-1B-7B only.", "",
           f"Commit `{m['commit']}`{' (dirty)' if m.get('dirty') else ''}, host `{m['host']}`, GPU {m['gpu']}, "
           f"started {m['started']}, {res['seconds'] / 60:.1f} min. Model `{res['model']}`: {res['n_layers']} layers, "
           f"top-{res['k']} of {res['n_experts']}. {res['n_prompts']:,} prompts (base and source of IOI-gen pairs; "
           f"{res['n_prompts_in']:,} in-distribution, {res['n_prompts'] - res['n_prompts_in']:,} held out), "
           f"names {res['n_names_in']} in / {res['n_names_heldout']} held out. E0 passed: {res['E0']['passed']}.", "",
           "## Behavior at the final position and route flips at S2..final", "",
           "| condition | acc | acc in / held-out | logit diff | KL (final) | top-1 agree | mean F S2..final | "
           "max F (layer) | mean F final | mean W S2..final | silent-flip share |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    b = res["BF16"]
    out.append(f"| BF16 | {b['acc']:.3f} | {b['acc_in']:.3f} / {b['acc_heldout']:.3f} | {b['logit_diff']:.2f} | 0 | 1 "
               f"| 0 | - | 0 | 0 | - |")
    for c in COND_ORDER:
        r = res[c]
        F = [d["flip_rate_s2end"] for d in r["layers"]]
        imax = max(range(len(F)), key=F.__getitem__)
        out.append(f"| {c} | {r['acc']:.3f} | {r['acc_in']:.3f} / {r['acc_heldout']:.3f} | {r['logit_diff']:.2f} | "
                   f"{r['kl_final']:.4f} | {r['top1_agree']:.3f} | {mean(r, 'flip_rate_s2end'):.3f} | "
                   f"{F[imax]:.3f} ({imax}) | {mean(r, 'flip_rate_final'):.3f} | "
                   f"{mean(r, 'weighted_flip_s2end'):.4f} | {r['silent_flip_share']:.3f} |")
    s = res["screening"]
    out += ["", "Silent-flip share: among prompts answered correctly by both BF16 and the condition, the share with "
            "a flipped top-k set at the final position in at least one layer.", "",
            "## E2 screening criteria (reported only, no decision depends on them)", "",
            f"- BF16 accuracy >= 90%: **{'yes' if s['bf16_acc_ge_0_9'] else 'no'}** ({b['acc']:.1%})",
            f"- W4 flip rate >= 10% on IOI positions: **{'yes' if s['w4_flip_ge_0_1'] else 'no'}** "
            f"(max over layers {s['w4_max_flip_s2end']:.1%}, mean {s['w4_mean_flip_s2end']:.1%}; {SHOW} has no "
            "selected sites, so the max over layers stands in for the candidate layers)", "",
            "## Per layer at W4 (S2..final)", "", "| layer | F S2..final | F final | W S2..final | R-only F S2..final |",
            "|---|---|---|---|---|"]
    for d, dr in zip(res["W4"]["layers"], res["R-only"]["layers"]):
        out.append(f"| {d['layer']} | {d['flip_rate_s2end']:.3f} | {d['flip_rate_final']:.3f} | "
                   f"{d['weighted_flip_s2end']:.4f} | {dr['flip_rate_s2end']:.3f} |")
    with open(os.path.join(OUT, f"{NAME}.md"), "w") as f:
        f.write("\n".join(out) + "\n")

    fig, (a, c, d) = plt.subplots(1, 3, figsize=(9.6, 2.7), gridspec_kw=dict(width_ratios=[1, 1.2, 1.2]))
    conds = ["BF16"] + COND_ORDER
    x = range(len(conds))
    a.bar(x, [res[c]["acc"] for c in conds], color=BLUE, zorder=2)
    a.set_xticks(x, conds, rotation=45, fontsize=7)
    a.set_ylim(0, 1.05)
    a.set_ylabel("IOI accuracy (IO vs S)")
    a2 = a.twinx()
    a2.plot(x, [res[c]["logit_diff"] for c in conds], color=ORANGE, marker="o")
    a2.set_ylabel("logit diff", color=ORANGE)
    a2.set_ylim(bottom=0)
    a2.grid(False)
    a.set_title("(a) Behavior", fontsize=9, loc="left", color=INK)
    for name, col in DOSE:
        L = res[name]["layers"]
        c.plot([e["layer"] for e in L], [e["flip_rate_s2end"] for e in L], color=col, marker="o", label=name)
    c.set_title("(b) Flip rate at S2..final", fontsize=9, loc="left", color=INK)
    for name, col, ls in (("R-only", YELLOW, "--"), ("W4", ORANGE, "-"), ("W4+R", VIOLET, "-")):
        L = res[name]["layers"]
        d.plot([e["layer"] for e in L], [e["flip_rate_final"] for e in L], color=col, marker="o", linestyle=ls,
               label=name)
    d.set_title("(c) Flip rate at the final token", fontsize=9, loc="left", color=INK)
    for p in (c, d):
        p.set_xlabel("MoE layer")
        p.set_ylabel(r"flip rate $F_\ell$")
        p.set_ylim(0, 1.18)  # room for a one-row legend above the curves
        p.legend(fontsize=6.5, ncol=5, loc="upper center", handlelength=1.2, columnspacing=0.8)
    fig.suptitle(f"Auxiliary model ({SHOW}), forward-only: IOI prompts", fontsize=10, color=INK)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{NAME}.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="granite")
    ap.add_argument("--n_in", type=int, default=1200, help="in-distribution pairs (2 prompts each)")
    ap.add_argument("--n_held", type=int, default=400, help="held-out pairs (2 prompts each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--report_only", action="store_true")
    _a = ap.parse_known_args()[0]
    NAME, SHOW = f"aux_{_a.model}_ioi", DISPLAY.get(_a.model, _a.model)
    a = ap.parse_args()
    if a.report_only:
        report(json.load(open(os.path.join(OUT, f"{NAME}.json"))))
    else:
        main(a)
