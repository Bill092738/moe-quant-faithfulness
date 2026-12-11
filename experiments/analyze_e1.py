"""E1 analysis: figures and Markdown tables from results/e1_atlas_<model>.json (CPU only).

    python analyze_e1.py            every e1_atlas_*.json present
    python analyze_e1.py granite    one model

Writes figures/e1_atlas_<model>.{pdf,png} and results/e1_summary_<model>.md.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "figures")

# same palette and style as the pilot figures
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd1"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 4, "savefig.bbox": "tight", "savefig.dpi": 300,
})

DOSE = [("W8", BLUE), ("W6", AQUA), ("W5", YELLOW), ("W4", ORANGE), ("W3", VIOLET)]
CHANNEL = [("R-only", YELLOW, "--"), ("W4", ORANGE, "-"), ("W4+R", VIOLET, "-")]
CONDS = ["W8", "W6", "W5", "W4", "W3", "W4+R", "R-only"]


def per_layer(r, key):
    L = r["layers"]
    return [d["layer"] for d in L], [d[key] for d in L]


def fig_atlas(res, model):
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0))
    (a, b), (c, d) = ax
    n_layers = res["n_layers"]
    ticks = range(0, n_layers, 3 if n_layers <= 16 else 4)

    for name, col in DOSE:
        x, y = per_layer(res[name], "flip_rate")
        a.plot(x, y, color=col, marker="o", label=name)
    a.set_title("(a) Dose-response: flip rate per layer", fontsize=9, loc="left", color=INK)

    for name, col, ls in CHANNEL:
        x, y = per_layer(res[name], "flip_rate")
        b.plot(x, y, color=col, marker="o", linestyle=ls, label=name)
    b.set_title("(b) Channel: router vs. rest", fontsize=9, loc="left", color=INK)

    li = res.get("W4_local_vs_inherited")
    if li:
        x = range(len(li["free"]))
        c.plot(x, li["free"], color=ORANGE, marker="o", label="W4, free")
        c.plot(x, li["upstream_pinned"], color=BLUE, marker="o", label="W4, layers < l pinned to BF16")
        c.set_title(f"(c) Local vs. inherited ({li['n_tokens']:,} tokens)", fontsize=9, loc="left", color=INK)

    for name, col in (("W8", BLUE), ("W4", ORANGE), ("W3", VIOLET)):
        mc = res[name]["margin_curve"]
        d.plot(np.arange(1, len(mc) + 1), [m["flip_rate"] for m in mc], color=col, marker="o", label=name)
    d.set_xticks(range(1, 11))
    d.set_xlabel("BF16 margin decile (k-th vs (k+1)-th logit)")
    d.set_ylabel("flip probability")
    d.set_title("(d) Small margins flip", fontsize=9, loc="left", color=INK)

    for p in (a, b, c):
        p.set_xlabel("MoE layer")
        p.set_ylabel(r"flip rate $F_\ell$")
        p.set_xticks(ticks)
    for p in (b, c, d):
        p.set_ylim(bottom=0)
        p.legend(fontsize=7)
    a.set_ylim(0, 1.18)  # room for a one-row legend above the W3 curve
    a.legend(fontsize=7, ncol=5, loc="upper center", handlelength=1.2, columnspacing=0.8)
    fig.suptitle(f"E1 route-flip atlas: {model} ({res['n_tokens']:,} WikiText-2 tokens, top-{res['k']} of "
                 f"{res['n_experts']})", fontsize=10, color=INK)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"e1_atlas_{model}.{ext}"))
    plt.close(fig)


def summary_md(res, model):
    m = res.get("meta", {})
    out = [f"# E1 summary: {model}", "",
           f"Commit `{m.get('commit')}`{' (dirty)' if m.get('dirty') else ''}, host `{m.get('host')}`, "
           f"GPU {m.get('gpu')}, started {m.get('started')}, {res['seconds'] / 60:.1f} min. "
           f"{res['n_tokens']:,} tokens, {res['n_layers']} layers, top-{res['k']} of {res['n_experts']} experts.", "",
           "## Global", "",
           "| condition | ppl | KL to BF16 | top-1 agree | mean F | max F (layer) | mean W | mean experts changed |",
           "|---|---|---|---|---|---|---|---|"]
    b = res["BF16"]
    out.append(f"| BF16 | {b['ppl']:.3f} | 0 | 1 | 0 | - | 0 | 0 |")
    for c in CONDS:
        r = res[c]
        F = [d["flip_rate"] for d in r["layers"]]
        out.append(f"| {c} | {r['ppl']:.3f} | {r['kl_mean']:.4f} | {r['top1_agree']:.3f} | {np.mean(F):.3f} | "
                   f"{max(F):.3f} ({int(np.argmax(F))}) | {np.mean([d['weighted_flip'] for d in r['layers']]):.4f} | "
                   f"{np.mean([d['mean_experts_changed'] for d in r['layers']]):.3f} |")
    pin = res.get("W4 pinned to BF16 routes")
    if pin:
        share = 1 - pin["kl_mean"] / res["W4"]["kl_mean"]
        out += ["", f"W4 with every route pinned to BF16: KL {pin['kl_mean']:.4f} (free W4: "
                f"{res['W4']['kl_mean']:.4f}), ppl {pin['ppl']:.3f}. Share of the W4 KL removed by pinning routes: "
                f"**{share:.1%}**; the rest is the perturbed computation."]
    rk = res["R-only"]["layers"]
    out += ["", f"Channel: R-only mean F {np.mean([d['flip_rate'] for d in rk]):.3f} vs W4 "
            f"{np.mean([d['flip_rate'] for d in res['W4']['layers']]):.3f} vs W4+R "
            f"{np.mean([d['flip_rate'] for d in res['W4+R']['layers']]):.3f}."]

    out += ["", "## Per layer at W4", "",
            "| layer | F free | F, upstream pinned | inherited share | A | W | experts changed | R-only F |",
            "|---|---|---|---|---|---|---|---|"]
    li = res.get("W4_local_vs_inherited")
    for i, d in enumerate(res["W4"]["layers"]):
        if li:
            fr, lo = li["free"][i], li["upstream_pinned"][i]
            loc = f"{fr:.3f} | {lo:.3f} | {(1 - lo / fr) if fr else 0:.1%}"
        else:
            loc = f"{d['flip_rate']:.3f} | - | -"
        out.append(f"| {d['layer']} | {loc} | {d['agreement']:.3f} | {d['weighted_flip']:.4f} | "
                   f"{d['mean_experts_changed']:.3f} | {rk[i]['flip_rate']:.3f} |")
    if li:
        out += ["", "F free and F upstream-pinned are on the first "
                f"{li['n_tokens']:,} tokens (the W4 column of the global table uses all tokens)."]

    out += ["", "## Margin curve at W4 (flip probability by BF16 margin decile)", "",
            "| decile | margin range | flip rate | n |", "|---|---|---|---|"]
    for i, mc in enumerate(res["W4"]["margin_curve"]):
        out.append(f"| {i + 1} | {mc['lo']:.3f} to {mc['hi']:.3f} | {mc['flip_rate']:.3f} | {mc['n']:,} |")
    with open(os.path.join(RES, f"e1_summary_{model}.md"), "w") as f:
        f.write("\n".join(out) + "\n")


def main(models):
    for model in models:
        res = json.load(open(os.path.join(RES, f"e1_atlas_{model}.json")))
        fig_atlas(res, model)
        summary_md(res, model)
        print("wrote", model)


if __name__ == "__main__":
    found = sorted(f[len("e1_atlas_"):-5] for f in os.listdir(RES) if f.startswith("e1_atlas_") and f.endswith(".json"))
    main(sys.argv[1:] or found)
