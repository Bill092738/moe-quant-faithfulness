"""F8: figures for E6 (+ group sizes) and E5b-d from results/final_summary_extra.json (CPU only).

    QMOE_TAG=final_ python analyze_figs.py   -> figures/e6_<tag>locate.{pdf,png}, figures/e5bcd_<tag>rerouting.{pdf,png}

Style follows analyze_e4.py: one categorical slot per site in a fixed order (validated palette: blue, orange, aqua,
yellow), each site also with its own marker shape (aqua and yellow are below 3:1 contrast on white, so identity never
rests on color alone), one y-axis per panel, recessive grid.
"""

import json
import os

import numpy as np

from analyze_e4 import FIG, RES, TAG

BLUE, ORANGE, AQUA, YELLOW, GRID, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e4e3df", "#191919", "#666666"
SITE_COLORS = [BLUE, ORANGE, AQUA, YELLOW]
SITE_MARKERS = ["o", "s", "^", "D"]
RANK_RAMP = ["#86b3e8", "#4a8ad9", "#1d5aa6", "#0d3a73"]  # one hue, light -> dark: r = 8, 4, 2, 1 (heavier swap = darker)


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.edgecolor": MUTED,
                         "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300, "lines.linewidth": 1.5})
    return plt


def ci(s):
    # a ratio's point estimate (rho_pin) can sit outside its percentile interval: clip the bars at 0
    return s["est"], max(0.0, s["est"] - s["ci95"][0]), max(0.0, s["ci95"][1] - s["est"])


def top_legend(fig, plt, sites, extra=()):
    """One shared legend row above the panels: the sites (color + marker), then any extra entries."""
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=c, marker=m, ms=4.5, lw=0) for c, m in zip(SITE_COLORS, SITE_MARKERS)][: len(sites)]
    labels = list(sites)
    for lab, face in extra:
        h.append(Line2D([], [], color=MUTED, marker="o", ms=4.5, lw=0, mfc=face))
        labels.append(lab)
    fig.legend(h, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.07), fontsize=8, handletextpad=0.3)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))


def fig_e6(E6):
    plt = style()
    sites = list(E6)
    conds = [c for c in ["W4", "W4-attn", "W4-exp", "W4-pre", "W4-post", "N4", "W4-g64", "W4-g32"] if c in E6[sites[0]]]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    # (a) Delta_T per condition, free routing (filled) and BF16 routes pinned (open)
    y0 = np.arange(len(conds))[::-1]
    off = np.linspace(-0.27, 0.27, len(sites))
    for i, k in enumerate(sites):
        for j, c in enumerate(conds):
            for which, face, dy in (("delta_T", SITE_COLORS[i], 0.0), ("delta_T_pinned", "white", 0.06)):
                e, lo, hi = ci(E6[k][c][which])
                ax[0].errorbar(e, y0[j] + off[i] + dy, xerr=[[lo], [hi]], fmt=SITE_MARKERS[i], ms=4, mfc=face,
                               color=SITE_COLORS[i], elinewidth=1, capsize=0, label=k if (j == 0 and which == "delta_T") else None)
    ax[0].axvline(0, color=MUTED, lw=0.8)
    ax[0].set_yticks(y0, conds)
    ax[0].set_xlabel(r"$\Delta_T$ (points); open = BF16 routes pinned")
    ax[0].set_title("(a) Which weights carry the drop", fontsize=9)
    # (b) group-size bracket: W5 (F1) vs W4 at group 32, 64, 128
    xs = ["W5 g128", "W4 g32", "W4 g64", "W4 g128"]
    for i, k in enumerate(sites):
        o = E6[k]
        if "F1_delta_T_W5" not in o or "W4-g32" not in o:
            continue
        pts = [o["F1_delta_T_W5"], o["W4-g32"]["delta_T"], o["W4-g64"]["delta_T"], o["W4"]["delta_T"]]
        e = [ci(p)[0] for p in pts]
        err = [[ci(p)[1] for p in pts], [ci(p)[2] for p in pts]]
        ax[1].errorbar(np.arange(4) + (i - 1.5) * 0.06, e, yerr=err, color=SITE_COLORS[i], marker=SITE_MARKERS[i], ms=4, capsize=0, label=k)
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[1].set_xticks(range(4), xs, fontsize=8)
    ax[1].set_ylabel(r"$\Delta_T$ (points)")
    ax[1].set_title("(b) Bit-width or group size?", fontsize=9)
    # (c) Delta_T against KL, every condition; N4 drawn hollow to compare with W4 at equal KL
    for i, k in enumerate(sites):
        for c in conds:
            e = E6[k][c]["delta_T"]["est"]
            ax[2].plot(E6[k][c]["kl"], e, SITE_MARKERS[i], ms=4.5, color=SITE_COLORS[i], mfc="white" if c == "N4" else SITE_COLORS[i])
            if i == 0 and c in ("W4", "N4", "W4-post", "W4-pre"):
                ax[2].annotate(c, (E6[k][c]["kl"], e), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK)
    ax[2].set_xlim(left=0)  # the KL range spans less than a decade: linear axis
    ax[2].set_xlabel("last-token KL to BF16 (IOI test prompts)")
    ax[2].set_ylabel(r"$\Delta_T$ (points)")
    ax[2].set_title("(c) Damage vs. output change (N4 hollow)", fontsize=9)
    fig.tight_layout()
    top_legend(fig, plt, sites, [("free routing", MUTED), ("BF16 routes pinned / N4", "white")])
    save(fig, f"e6_{TAG}locate")
    plt.close(fig)


def fig_e5(E5):
    plt = style()
    sites = list(E5)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    # (a) forced heavy flips, per site (the site mean would hide L9's opposite sign): rank 1 solid, rank 2 dashed;
    # ranks 4 and 8 stay within a few points everywhere and are left to the table
    from matplotlib.lines import Line2D

    depths = ["1", "2", "4", "all"]
    for i, k in enumerate(sites):
        for r, ls in ((1, "-"), (2, "--")):
            vals = [E5[k]["forced"][f"r{r}_d{d}"] for d in depths]
            ys = [v["delta"]["est"] if "delta" in v else np.nan for v in vals]
            lo = [v["delta"]["est"] - v["delta"]["ci95"][0] if "delta" in v else 0 for v in vals]
            hi = [v["delta"]["ci95"][1] - v["delta"]["est"] if "delta" in v else 0 for v in vals]
            x = np.arange(4) + (i - 1.5) * 0.05
            ax[0].errorbar(x, ys, yerr=[lo, hi], color=SITE_COLORS[i], marker=SITE_MARKERS[i], ms=3.5 if r == 1 else 3,
                           ls=ls, lw=1.5 if r == 1 else 1.0, elinewidth=0.8, capsize=0, mfc=SITE_COLORS[i] if r == 1 else "white")
            for xx, v in zip(x, vals):
                if v["acc"] < 90:
                    ax[0].plot(xx, 0, "x", color=SITE_COLORS[i], ms=5)
    ax[0].axhline(0, color=MUTED, lw=0.8)
    ax[0].set_xticks(range(4), [f"{d} layer{'s' if d != '1' else ''}" for d in depths], fontsize=8)
    ax[0].set_ylabel(r"$I_{BB}$ − IIA under forced swap (points)")
    ax[0].set_title("(a) Forced heavy flips, BF16 weights", fontsize=9)
    ax[0].legend([Line2D([], [], color=MUTED, ls="-"), Line2D([], [], color=MUTED, ls="--", lw=1)],
                 ["top-1 expert swapped", "top-2 expert swapped"], fontsize=7, loc="upper right")
    ax[0].set_ylim(top=ax[0].get_ylim()[1] + 8)
    # (b) rho_pin: index-only vs index + gate weights, W4 and W3
    bits = list(E5[sites[0]]["gate"])
    w = 0.8 / len(sites)
    for i, k in enumerate(sites):
        for j, b in enumerate(bits):
            for m, (kind, face) in enumerate((("index_only", SITE_COLORS[i]), ("gate", "white"))):
                e, lo, hi = ci(E5[k]["gate"][b][kind]["rho_pin"])
                x = j * 2 + m + (i - (len(sites) - 1) / 2) * w
                ax[1].errorbar(x, e, yerr=[[lo], [hi]], fmt=SITE_MARKERS[i], ms=4,
                               color=SITE_COLORS[i], mfc=face, capsize=0, label=k if (j == 0 and m == 0) else None)
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[1].set_xticks(range(2 * len(bits)), [f"{b}\n{lab}" for b in bits for lab in ("index", "index+gate")], fontsize=7)
    ax[1].set_ylabel(r"$\rho_{pin}$ (share of the drop recovered)")
    ax[1].set_title("(b) Pinning gate weights too", fontsize=9)
    # (c) selective pinning at W4, with the bootstrap interval (all effects are under one point)
    for i, k in enumerate(sites):
        taus = sorted(E5[k]["selective"], key=float)
        x = np.array([float(t) for t in taus]) + (i - 1.5) * 0.003
        st = [E5[k]["selective"][t]["minus_QQ"] for t in taus]
        y = [v["est"] for v in st]
        err = [[v["est"] - v["ci95"][0] for v in st], [v["ci95"][1] - v["est"] for v in st]]
        ax[2].errorbar(x, y, yerr=err, color=SITE_COLORS[i], marker=SITE_MARKERS[i], ms=4, elinewidth=0.8, capsize=0, label=k)
    ax[2].axhline(0, color=MUTED, lw=0.8)
    ax[2].set_ylim(-3, 3)
    ax[2].set_xlabel(r"$\tau$ (dropped gate mass above which a row is pinned)")
    ax[2].set_ylabel(r"IIA − $I_{QQ}$ at W4 (points)")
    ax[2].set_title("(c) Pinning only the heavy flips", fontsize=9)
    fig.tight_layout()
    top_legend(fig, plt, sites, [("index pins", MUTED), ("index + gate pins", "white")])
    save(fig, f"e5bcd_{TAG}rerouting")
    plt.close(fig)


def main():
    d = json.load(open(os.path.join(RES, f"{TAG}summary_extra.json")))
    if "E6" in d:
        fig_e6(d["E6"])
        print("E6 figure written")
    if "E5bcd" in d:
        fig_e5(d["E5bcd"])
        print("E5b-d figure written")


if __name__ == "__main__":
    main()
