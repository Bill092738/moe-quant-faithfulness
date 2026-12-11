"""S4: robustness of the E4 + E5a results (CPU only), from results/e4_seed*.json.

The main analysis (analyze_e4.py) pools 3 seeds in a hierarchical bootstrap. With only 3 seeds at the
top level that interval can be too narrow, so this script adds:
  1. per-seed estimates and sign counts (Delta_T, E_r, E_w, rho_pin at W4 and W3);
  2. a seed-level t interval over the 3 per-seed Delta_T (2 degrees of freedom, conservative) next to
     the hierarchical and the pairs-only bootstrap;
  3. the noise floor per seed: validation and test IIA of the two independent best-of-K BF16 fits;
  4. Delta_T at W4 by BF16 logit-difference quintile of the base prompt (are low-margin pairs more fragile?);
  5. Delta_T at W4 by template.

    python analyze_e4_robust.py     -> results/e4_robustness.{md,json}, figures/e4_robustness.{pdf,png}
"""

import json
import os

import numpy as np

import stats
from analyze_e4 import BITS, FIG, RES, TAG, fmt, load, pts

T_975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912}  # scipy.stats.t.ppf(0.975, df)


def per_seed(S, runs, b):
    rows = []
    for s, r in zip(S, runs):
        c = s["cells"]
        bb, qq, qb, bq = (pts(c[k]) for k in ("BB", f"QQ_{b}", f"QB_{b}", f"BQ_{b}"))
        e_r = ((bq - bb) + (qq - qb)) / 2
        e_w = ((qb - bb) + (qq - bq)) / 2
        d = bb - qq
        rows.append(dict(seed=r["seed"], I_BB=bb, delta_T=d, E_r=e_r, E_w=e_w,
                         rho_pin=(qb - qq) / d if d else float("nan")))
    return rows


def t_interval(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return dict(est=float(x.mean()), ci95=(float("nan"), float("nan")))
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return dict(est=float(m), ci95=(float(m - T_975[len(x) - 1] * se), float(m + T_975[len(x) - 1] * se)))


def masked_delta(S, masks, a="BB", b="QQ_W4"):
    """Delta_T within a subset of test pairs (mask per seed), hierarchical bootstrap."""
    data = []
    for s, m in zip(S, masks):
        m = np.asarray(m, float)
        data.append(dict(A=np.asarray(s["cells"][a], float) * m, B=np.asarray(s["cells"][b], float) * m, M=m))
    return stats.summarize(*stats.bootstrap(lambda x: 100 * (x["A"] - x["B"]) / x["M"], data))


def site_robust(runs, key):
    S = [r["sites"][key] for r in runs]
    out = {}
    for b in BITS:
        rows = per_seed(S, runs, b)
        data = [dict(BB=s["cells"]["BB"], QQ=s["cells"][f"QQ_{b}"]) for s in S]
        out[b] = dict(
            per_seed=rows,
            sign_delta_T=int(sum(r["delta_T"] > 0 for r in rows)),
            sign_E_w=int(sum(r["E_w"] < 0 for r in rows)),
            abs_E_r_lt_2=int(sum(abs(r["E_r"]) < 2 for r in rows)),
            delta_T_hier=stats.paired_diff(data, "BB", "QQ"),
            delta_T_pairs_only=stats.paired_diff(data, "BB", "QQ", resample_seeds=False),
            delta_T_seed_t=t_interval([r["delta_T"] for r in rows]),
        )
    out["noise_floor"] = [dict(seed=r["seed"], val_orig=100 * max(s["val_iia_orig"]), val_second=100 * max(s["val_iia_bf16_second"]),
                               val_restarts=[100 * v for v in s["val_iia_orig"] + s["val_iia_bf16_second"]],
                               test_orig=pts(s["cells"]["BB"]), test_second=pts(s["bf16_second"]))
                          for s, r in zip(S, runs)]
    # margin quintiles (BF16 logit difference of the base prompt), cut per seed
    out["margin_quintiles"] = []
    for q in range(5):
        masks, lo_hi = [], []
        for r in runs:
            ld = np.asarray(r["test_bf16_logit_diff"], float)
            lo, hi = np.quantile(ld, [q / 5, (q + 1) / 5])
            masks.append((ld >= lo) & ((ld <= hi) if q == 4 else (ld < hi)))
            lo_hi.append((float(lo), float(hi)))
        res = masked_delta(S, masks)
        res["logit_diff_range"] = (float(np.mean([x[0] for x in lo_hi])), float(np.mean([x[1] for x in lo_hi])))
        out["margin_quintiles"].append(res)
    # templates
    temps = sorted(set(runs[0]["test_templates"]))
    out["templates"] = {}
    for t in temps:
        masks = [np.asarray(r["test_templates"]) == t for r in runs]
        res = masked_delta(S, masks)
        res["n"] = int(sum(m.sum() for m in masks))
        res["I_BB"] = float(np.mean(np.concatenate([np.asarray(s["cells"]["BB"], float)[m] for s, m in zip(S, masks)]))) * 100
        out["templates"][str(t)] = res
    return out


def figure(summary, sites):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, YELLOW, GRID, INK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e4e3df", "#6b6a66"
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300})
    cols, marks = [BLUE, ORANGE, AQUA, YELLOW], ["o", "s", "^", "D"]
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.7))
    # left: per-seed Delta_T at W4 and W3, with the hierarchical CI
    w = 0.8 / len(sites)
    for i, key in enumerate(sites):
        for j, b in enumerate(BITS):
            x = j + (i - (len(sites) - 1) / 2) * w
            o = summary[key][b]
            h = o["delta_T_hier"]
            ax[0].errorbar(x, h["est"], yerr=[[h["est"] - h["ci95"][0]], [h["ci95"][1] - h["est"]]], color=cols[i],
                           marker=marks[i], ms=5, capsize=2, label=key if j == 0 else None)
            ax[0].scatter([x + w * 0.3] * len(o["per_seed"]), [r["delta_T"] for r in o["per_seed"]], s=9,
                          facecolor="none", edgecolor=cols[i], linewidth=0.8, zorder=3)
    ax[0].axhline(0, color=INK, linewidth=0.8)
    ax[0].set_xticks(range(len(BITS)), BITS)
    ax[0].set_ylabel(r"$\Delta_T$ (points)")
    ax[0].set_title(rf"$\Delta_T$: pooled 95% CI and the {len(summary[sites[0]]["W4"]["per_seed"])} seeds (open)", fontsize=9)
    ax[0].legend(fontsize=7, loc="lower right")
    # right: Delta_T at W4 by BF16 logit-difference quintile
    for i, key in enumerate(sites):
        q = summary[key]["margin_quintiles"]
        y = [r["est"] for r in q]
        lo = [r["est"] - r["ci95"][0] for r in q]
        hi = [r["ci95"][1] - r["est"] for r in q]
        ax[1].errorbar(np.arange(5) + (i - 1.5) * 0.08, y, yerr=[lo, hi], color=cols[i], marker=marks[i], ms=4,
                       capsize=2, linewidth=1.5, label=key)
    ax[1].axhline(0, color=INK, linewidth=0.8)
    ax[1].set_xticks(range(5), ["Q1\n(low)", "Q2", "Q3", "Q4", "Q5\n(high)"])
    ax[1].set_xlabel("BF16 IO-S logit difference of the base prompt (quintile)")
    ax[1].set_title(r"$\Delta_T$ at W4 by BF16 margin", fontsize=9)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"e4_{TAG}robustness.{ext}"))


def main():
    runs, files = load()
    sites = list(runs[0]["sites"])
    summary = {key: site_robust(runs, key) for key in sites}
    n = len(runs)
    L = ["# E4 + E5a robustness (OLMoE-1B-7B)", "",
         f"Seeds {[r['seed'] for r in runs]}. IIA in points. Generated by `analyze_e4_robust.py`.", "",
         "## 1. Per-seed estimates", "",
         "| site | bits | seed | I_BB | Delta_T | E_r | E_w | rho_pin |", "|---|---|---|---|---|---|---|---|"]
    for k in sites:
        for b in BITS:
            for r in summary[k][b]["per_seed"]:
                L.append(f"| {k} | {b} | {r['seed']} | {r['I_BB']:.1f} | {r['delta_T']:+.1f} | {r['E_r']:+.1f} | {r['E_w']:+.1f} | {r['rho_pin']:+.2f} |")
    L += ["", "Sign counts over seeds:", "", "| site | bits | Delta_T > 0 | E_w < 0 | abs(E_r) < 2 |", "|---|---|---|---|---|"]
    for k in sites:
        for b in BITS:
            o = summary[k][b]
            L.append(f"| {k} | {b} | {o['sign_delta_T']}/{n} | {o['sign_E_w']}/{n} | {o['abs_E_r_lt_2']}/{n} |")
    L += ["", "## 2. Delta_T under three intervals", "",
          "Hierarchical bootstrap (seeds, then pairs; the main analysis), pairs-only bootstrap (seeds fixed), and a t interval "
          f"over the {n} per-seed estimates ({n - 1} df, the most conservative).", "",
          "| site | bits | hierarchical | pairs only | seed-level t |", "|---|---|---|---|---|"]
    for k in sites:
        for b in BITS:
            o = summary[k][b]
            L.append(f"| {k} | {b} | {fmt(o['delta_T_hier'])} | {fmt(o['delta_T_pairs_only'])} | {fmt(o['delta_T_seed_t'])} |")
    L += ["", "## 3. Noise floor per seed (two independent best-of-K BF16 fits)", "",
          "Each fit is the best of K restarts by validation IIA; the last column is the range of validation IIA over all 2K restarts.", "",
          "| site | seed | val IIA, fit 1 | val IIA, fit 2 | test IIA, fit 1 | test IIA, fit 2 | test difference | val range, all restarts |",
          "|---|---|---|---|---|---|---|---|"]
    for k in sites:
        for r in summary[k]["noise_floor"]:
            L.append(f"| {k} | {r['seed']} | {r['val_orig']:.1f} | {r['val_second']:.1f} | {r['test_orig']:.1f} | {r['test_second']:.1f} | "
                     f"{r['test_second'] - r['test_orig']:+.1f} | {min(r['val_restarts']):.1f}–{max(r['val_restarts']):.1f} |")
    L += ["", "## 4. Delta_T at W4 by BF16 logit-difference quintile of the base prompt", "",
          "| site | " + " | ".join(f"Q{q + 1}" for q in range(5)) + " |", "|---|" + "---|" * 5]
    rng = summary[sites[0]]["margin_quintiles"]
    L.append("| logit diff range | " + " | ".join(f"{r['logit_diff_range'][0]:.1f}–{r['logit_diff_range'][1]:.1f}" for r in rng) + " |")
    for k in sites:
        L.append(f"| {k} | " + " | ".join(fmt(r) for r in summary[k]["margin_quintiles"]) + " |")
    temps = list(summary[sites[0]]["templates"])
    L += ["", "## 5. Delta_T at W4 by template", "",
          f"| template | n ({n} seeds) | " + " | ".join(f"{k} I_BB" for k in sites) + " | " + " | ".join(f"{k} Delta_T" for k in sites) + " |",
          "|---|---|" + "---|" * (2 * len(sites))]
    for t in temps:
        row = [summary[k]["templates"][t] for k in sites]
        L.append(f"| {t} | {row[0]['n']} | " + " | ".join(f"{r['I_BB']:.1f}" for r in row) + " | "
                 + " | ".join(fmt(r) for r in row) + " |")
    open(os.path.join(RES, f"e4_{TAG}robustness.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(files=[os.path.basename(f) for f in files], sites=summary),
              open(os.path.join(RES, f"e4_{TAG}robustness.json"), "w"), indent=1, default=float)
    figure(summary, sites)
    print("\n".join(L))


if __name__ == "__main__":
    main()
