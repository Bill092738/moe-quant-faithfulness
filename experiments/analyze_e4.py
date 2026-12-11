"""S4: statistics, verdicts and figures for E4 + E5a (+ E7, E8) from results/e4_seed*.json (CPU only).

Per site and bit-width (W4, W3), with the paired hierarchical bootstrap of stats.py:
  H1     Delta_T = I_BB - I_QQ, Delta_acc (points), Holm over sites x bit-widths -> verdict
  H2/H2' the 2x2: E_r, E_w, E_wr, rho_pin -> verdicts
  drift  re-fit IIA vs the BF16 noise floor (second BF16 fit), cross-evaluation of the re-fit on BF16
  dose   transfer drop at W8..W3 and W4+R, against bit-width and against the IOI final-token KL of E2
  H3     transfer IIA by quintile of the flip mass Phi (W4), each quintile minus the aggregate
  E8     no intervention, random subspace, shuffled labels; held-out templates and names

    python analyze_e4.py            -> results/e4_summary.{md,json}, figures/e4_main.{pdf,png}
    QMOE_TAG=final_ python analyze_e4.py   -> the same from results/e4_final_seed*.json, with the prefix final_
"""

import glob
import json
import os
import sys

import numpy as np

import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("QMOE_RES", os.path.join(HERE, "results"))
FIG = os.environ.get("QMOE_FIG", os.path.join(HERE, "..", "figures"))
BITS = ["W4", "W3"]
DOSE = ["W8", "W6", "W5", "W4", "W3", "W4+R"]
MIN_IBB = 70  # points
MIN_IBB_HELDOUT = 60  # own bar for the held-out templates and names (decided 12/03, before the final F1 analysis)
TAG = os.environ.get("QMOE_TAG", "")  # result prefix, e.g. "final_" for the final round (F1)


def load():
    files = sorted(f for f in glob.glob(os.path.join(RES, f"e4_{TAG}seed*.json")))
    return [json.load(open(f)) for f in files], files


def pts(x):
    return 100 * float(np.mean(x))


def fmt(s, d=1):
    return f"{s['est']:+.{d}f} [{s['ci95'][0]:+.{d}f}, {s['ci95'][1]:+.{d}f}]"


def site_analysis(runs, key, kl):
    S = [r["sites"][key] for r in runs]
    out = dict(n_test=[len(s["cells"]["BB"]) for s in S])
    out["I_BB"] = np.mean([pts(s["cells"]["BB"]) for s in S])
    for b in BITS:
        data = [dict(BB=s["cells"]["BB"], QQ=s["cells"][f"QQ_{b}"], QB=s["cells"][f"QB_{b}"], BQ=s["cells"][f"BQ_{b}"]) for s in S]
        o = out[b] = {c: float(np.mean([pts(d[c]) for d in data])) for c in ("QQ", "QB", "BQ")}
        o["delta_T"] = stats.paired_diff(data, "BB", "QQ")
        o["delta_acc"] = float(np.mean([100 * (r["acc"]["BF16"] - r["acc"][b]) for r in runs]))
        o["2x2"] = stats.two_by_two(data)
        o["H2"], o["H2_prime"] = stats.verdict_h2(o["2x2"]), stats.verdict_h2_prime(o["2x2"])
        o["mcnemar_BB_vs_QQ"] = [stats.mcnemar_exact(d["BB"], d["QQ"]) for d in data]
        # drift: re-fit vs the BF16 noise floor, and the re-fit read back on BF16 (cross-evaluation)
        dd = [dict(second=s["bf16_second"], refit=s["refit"][b]["iia"], cross=s["cross"][f"refit_{b}_on_BF16"], BB=s["cells"]["BB"]) for s in S]
        o["refit"] = float(np.mean([pts(d["refit"]) for d in dd]))
        o["refit_minus_floor"] = stats.paired_diff(dd, "refit", "second")
        o["cross_refit_on_BF16"] = float(np.mean([pts(d["cross"]) for d in dd]))
        o["overlap_refit_orig"] = float(np.mean([s["refit"][b]["overlap_with_orig"] for s in S]))
        # held-out templates and names (transfer only)
        hd = [dict(BB=s["heldout"]["BB"], QQ=s["heldout"][f"QQ_{b}"]) for s in S]
        o["heldout_I_BB"] = float(np.mean([pts(d["BB"]) for d in hd]))
        o["heldout_delta_T"] = stats.paired_diff(hd, "BB", "QQ")
        o["heldout_delta_acc"] = float(np.mean([100 * (r["acc_heldout"]["BF16"] - r["acc_heldout"][b]) for r in runs]))
    out["bf16_second"] = float(np.mean([pts(s["bf16_second"]) for s in S]))
    out["floor_minus_BB"] = stats.paired_diff([dict(BB=s["cells"]["BB"], second=s["bf16_second"]) for s in S], "second", "BB")
    out["overlap_bf16_second"] = float(np.mean([s["overlap_bf16_second"] for s in S]))
    out["controls"] = {c: float(np.mean([pts(s[f"control_{c}"]) for s in S])) for c in ("no_intervention", "random_subspace", "shuffled_labels")}
    # dose-response
    out["dose"] = {}
    for c in DOSE:
        dd = [dict(BB=s["cells"]["BB"], QQ=s["transfer"][c]) for s in S]
        out["dose"][c] = dict(transfer=float(np.mean([pts(d["QQ"]) for d in dd])), delta_T=stats.paired_diff(dd, "BB", "QQ"), kl=kl.get(c))
    # H3: quintiles of the flip mass at W4, per seed
    quint, top = [], None
    for q in range(5):
        dd = []
        for s in S:
            phi, qq = np.asarray(s["phi"]["W4"]), np.asarray(s["cells"]["QQ_W4"], dtype=float)
            lo, hi = np.quantile(phi, [q / 5, (q + 1) / 5])
            mask = ((phi >= lo) & (phi <= hi) if q == 4 else (phi >= lo) & (phi < hi)).astype(float)
            dd.append(dict(QQ=qq, SUB=qq * mask, M=mask))
        r = stats.summarize(*stats.bootstrap(lambda m: 100 * m["SUB"] / m["M"] - m["QQ"], dd))
        r["iia"] = float(np.mean([100 * (d["SUB"].sum() / d["M"].sum()) for d in dd]))
        quint.append(r)
    out["H3_quintiles"] = quint
    out["H3"] = stats.verdict_h3(quint[4], quint)
    out["phi_mean_W4"] = float(np.mean([np.mean(s["phi"]["W4"]) for s in S]))
    return out


def figure(summary, sites):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, YELLOW, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e4e3df"
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300})
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.7))
    xs = ["W8", "W6", "W5", "W4", "W3"]
    for key, col in zip(sites, cols):
        d = summary[key]["dose"]
        y = [d[c]["delta_T"]["est"] for c in xs]
        lo = [d[c]["delta_T"]["est"] - d[c]["delta_T"]["ci95"][0] for c in xs]
        hi = [d[c]["delta_T"]["ci95"][1] - d[c]["delta_T"]["est"] for c in xs]
        ax[0].errorbar(range(len(xs)), y, yerr=[lo, hi], color=col, marker="o", capsize=2, label=key)
        kx = [d[c]["kl"] for c in xs]
        if all(v is not None for v in kx):
            ax[1].plot(kx, y, color=col, marker="o", label=key)
    ax[0].set_xticks(range(len(xs)), xs)
    ax[0].set_ylabel(r"$\Delta_T = I_{BB} - I_{QQ}$ (points)")
    ax[0].set_title("Dose-response", fontsize=9)
    ax[0].legend()
    ax[1].set_xscale("log")
    ax[1].set_xlabel("IOI final-token KL to BF16 (E2)")
    ax[1].set_title(r"$\Delta_T$ against KL", fontsize=9)
    # 2x2 cells at W4
    w = 0.8 / len(sites)
    cells = [("BB", "BF16 w, BF16 r"), ("BQ", "BF16 w, W4 r"), ("QB", "W4 w, BF16 r"), ("QQ", "W4 w, W4 r")]
    for i, key in enumerate(sites):
        s = summary[key]
        vals = [s["I_BB"], s["W4"]["BQ"], s["W4"]["QB"], s["W4"]["QQ"]]
        ax[2].bar(np.arange(4) + (i - (len(sites) - 1) / 2) * w, vals, w, color=cols[i % len(cols)], label=key)
    ax[2].set_xticks(range(4), [c[1] for c in cells], rotation=20, fontsize=7)
    lo = min(min(summary[k]["W4"]["QQ"], summary[k]["W4"]["QB"]) for k in sites)
    ax[2].set_ylim(max(0, lo - 10), 100)
    ax[2].set_ylabel("IIA (%)")
    ax[2].set_title(r"$2\times2$ route pinning, W4", fontsize=9)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"e4_{TAG}main.{ext}"))


def main():
    runs, files = load()
    if not runs:
        sys.exit("no results/e4_seed*.json")
    e2 = json.load(open(os.path.join(RES, "e2_behavior_olmoe.json")))
    kl = {c: v["kl_final"] for c, v in e2["in"]["conditions"].items()}
    sites = list(runs[0]["sites"])
    summary = {key: site_analysis(runs, key, kl) for key in sites}
    # H1 with Holm over sites x bit-widths
    fam = [(key, b) for key in sites for b in BITS]
    adj = stats.holm([summary[k][b]["delta_T"]["p"] for k, b in fam])
    for (k, b), p in zip(fam, adj):
        summary[k][b]["delta_T"]["p_holm"] = float(p)
    verdicts = {}
    for b in BITS:
        verdicts[f"H1_{b}"] = stats.verdict_h1([dict(delta_T=summary[k][b]["delta_T"], delta_acc=summary[k][b]["delta_acc"],
                                                     p_holm=summary[k][b]["delta_T"]["p_holm"]) for k in sites])
    # held-out H1: same rule as H1, only at sites whose held-out I_BB passes its own bar (60), Holm over those sites x bits
    ok_h = [k for k in sites if min(summary[k][b]["heldout_I_BB"] for b in BITS) >= MIN_IBB_HELDOUT]
    fam_h = [(k, b) for k in ok_h for b in BITS]
    for (k, b), p in zip(fam_h, stats.holm([summary[k][b]["heldout_delta_T"]["p"] for k, b in fam_h]) if fam_h else []):
        summary[k][b]["heldout_delta_T"]["p_holm"] = float(p)
    for b in BITS:
        v = stats.verdict_h1([dict(delta_T=summary[k][b]["heldout_delta_T"], delta_acc=summary[k][b]["heldout_delta_acc"],
                                   p_holm=summary[k][b]["heldout_delta_T"]["p_holm"]) for k in ok_h]) if len(ok_h) >= 2 else "n/a (fewer than 2 sites pass)"
        skipped = [k for k in sites if k not in ok_h]
        verdicts[f"H1_heldout_{b}"] = v + (f" (held-out I_BB < {MIN_IBB_HELDOUT}, not judged: {', '.join(skipped)})" if skipped else "")
    # G4: a verdict needs a non-vacuous BF16 explanation (the E3 bar, I_BB >= 70)
    weak = [k for k in sites if summary[k]["I_BB"] < MIN_IBB]
    for k in weak:
        for b in BITS:
            summary[k][b]["H2"] = summary[k][b]["H2_prime"] = f"n/a (I_BB < {MIN_IBB})"
        summary[k]["H3"] = f"n/a (I_BB < {MIN_IBB})"
    if weak:
        for b in BITS:
            verdicts[f"H1_{b}"] += f" (sites with I_BB < {MIN_IBB}: {', '.join(weak)})"

    seeds = [r["seed"] for r in runs]
    L = [f"# E4 + E5a summary (OLMoE-1B-7B)", "",
         f"Seeds {seeds}; best-of-{runs[0]['meta']['args']['k']} DAS restarts, rank {runs[0]['meta']['args']['rank']}, "
         f"{runs[0]['meta']['args']['epochs']} epochs; commits {sorted(set(r['meta']['commit'] for r in runs))}. "
         f"Test pairs per seed: {summary[sites[0]]['n_test']}. All numbers are IIA in percentage points; brackets are "
         f"95% paired hierarchical bootstrap CIs ({stats.N_BOOT:,} resamples, pairs within seeds, then seeds).", "",
         "## Verdicts (decision rules of the plan, Table 2)", "",
         "| | " + " | ".join(sites) + " |", "|---|" + "---|" * len(sites)]
    for b in BITS:
        L.append(f"| H1 at {b} (all sites) | " + verdicts[f"H1_{b}"] + " |" * len(sites))
        L.append(f"| H2 at {b} | " + " | ".join(summary[k][b]["H2"] for k in sites) + " |")
        L.append(f"| H2' at {b} | " + " | ".join(summary[k][b]["H2_prime"] for k in sites) + " |")
    for b in BITS:
        L.append(f"| H1 at {b}, held-out templates/names (bar I_BB >= {MIN_IBB_HELDOUT}) | " + verdicts[f"H1_heldout_{b}"] + " |" * len(sites))
    L.append("| H3 at W4 | " + " | ".join(summary[k]["H3"] for k in sites) + " |")
    L += ["", "## H1: transfer", "", "| site | bits | I_BB | I_QQ | Delta_T [95% CI] | Holm p | Delta_acc | held-out I_BB | held-out Delta_T |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in sites:
        for b in BITS:
            o = summary[k][b]
            L.append(f"| {k} | {b} | {summary[k]['I_BB']:.1f} | {o['QQ']:.1f} | {fmt(o['delta_T'])} | {o['delta_T']['p_holm']:.4f} | "
                     f"{o['delta_acc']:+.2f} | {o['heldout_I_BB']:.1f} | {fmt(o['heldout_delta_T'])} |")
    L += ["", "## E5a: 2x2 route pinning", "", "| site | bits | I_BB | I_BQ | I_QB | I_QQ | E_r | E_w | E_wr | rho_pin [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sites:
        for b in BITS:
            o, t = summary[k][b], summary[k][b]["2x2"]
            L.append(f"| {k} | {b} | {summary[k]['I_BB']:.1f} | {o['BQ']:.1f} | {o['QB']:.1f} | {o['QQ']:.1f} | {fmt(t['E_r'])} | "
                     f"{fmt(t['E_w'])} | {fmt(t['E_wr'])} | {t['rho_pin']['est']:.2f} [{t['rho_pin']['ci95'][0]:.2f}, {t['rho_pin']['ci95'][1]:.2f}] |")
    L += ["", "## Drift: re-fit and cross-evaluation", "",
          "| site | bits | re-fit IIA | BF16 noise floor | re-fit minus floor | re-fit read on BF16 | overlap re-fit/orig | overlap BF16 fits |",
          "|---|---|---|---|---|---|---|---|"]
    for k in sites:
        for b in BITS:
            o = summary[k][b]
            L.append(f"| {k} | {b} | {o['refit']:.1f} | {summary[k]['bf16_second']:.1f} | {fmt(o['refit_minus_floor'])} | "
                     f"{o['cross_refit_on_BF16']:.1f} | {o['overlap_refit_orig']:.2f} | {summary[k]['overlap_bf16_second']:.2f} |")
    L += ["", "Second BF16 fit minus the first (noise floor): " + ", ".join(f"{k} {fmt(summary[k]['floor_minus_BB'])}" for k in sites), "",
          "## Dose-response (transfer)", "", "| site | " + " | ".join(DOSE) + " |", "|---|" + "---|" * len(DOSE)]
    for k in sites:
        L.append(f"| {k} | " + " | ".join(fmt(summary[k]["dose"][c]["delta_T"]) for c in DOSE) + " |")
    L.append("| IOI KL (E2) | " + " | ".join(f"{kl[c]:.4f}" for c in DOSE) + " |")
    L += ["", "## H3: transfer IIA at W4 by quintile of the flip mass Phi", "",
          "| site | mean Phi | " + " | ".join(f"Q{q + 1}" for q in range(5)) + " | top minus aggregate |", "|---|---|" + "---|" * 6]
    for k in sites:
        q = summary[k]["H3_quintiles"]
        L.append(f"| {k} | {summary[k]['phi_mean_W4']:.2f} | " + " | ".join(f"{x['iia']:.1f}" for x in q) + f" | {fmt(q[4])} |")
    L += ["", "## E8 controls (BF16, mean over seeds)", "", "| site | no intervention | random subspace | shuffled labels |", "|---|---|---|---|"]
    for k in sites:
        c = summary[k]["controls"]
        L.append(f"| {k} | {c['no_intervention']:.1f} | {c['random_subspace']:.1f} | {c['shuffled_labels']:.1f} |")
    open(os.path.join(RES, f"e4_{TAG}summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(files=[os.path.basename(f) for f in files], verdicts=verdicts, sites=summary),
              open(os.path.join(RES, f"e4_{TAG}summary.json"), "w"), indent=1, default=float)
    figure(summary, sites)
    print("\n".join(L))


if __name__ == "__main__":
    main()
