"""F4 + F8: statistics for the final-round experiments beyond E4/E5a (CPU only).

Sections (each is skipped if its result files are missing):
  E6   (results/e6_<tag>seed*.json)    Delta_T per partial/altered quantization, free and with BF16 routes pinned;
                                        additivity attn + exp vs all; pre vs post; N4 vs W4 at their KL; group 128/64/32
  E5b  (results/e5bcd_<tag>seed*.json) index-only vs gate-weight pinning (E_r, E_w, rho_pin for both)
  E5c                                   forced heavy flips: accuracy and Delta_T per dose (rank x depth); doses with
                                        accuracy < 90% are reported but not tested (plan, E5c)
  E5d                                   selective pinning: IIA per tau vs QQ and QB
  E7   (results/e4_<tag>seed*.json)    logistic regression of y_QQ on the flip mass Phi, controlling for the BF16 logit
                                        difference, template and seed, on pairs with y_BB = 1; Phi quintiles per 2x2 cell
  E8   (results/e8_*.json)              randomly initialized model; controls on W4

All IIA effects are in points with 95% paired hierarchical bootstrap CIs (stats.py). Delta_T under a new condition is
computed on the pairs that the condition still answers correctly (both prompts), the both-correct rule of the plan.

    QMOE_TAG=final_ python analyze_final.py     -> results/final_summary_extra.{md,json}
"""

import glob
import json
import os

import numpy as np

import stats
from analyze_e4 import RES, TAG, fmt, pts

MIN_PAIRS = 300  # plan: conditions with fewer test pairs per seed are reported but not tested
MIN_ACC = 90.0  # plan, E5c


def load(prefix):
    files = sorted(glob.glob(os.path.join(RES, f"{prefix}{TAG}seed*.json")))
    return [json.load(open(f)) for f in files]


def masked(a_list, b_list, masks):
    """100 * mean over masked pairs of (a - b), hierarchical bootstrap over seeds and pairs."""
    data = []
    for a, b, m in zip(a_list, b_list, masks):
        m = np.asarray(m, float)
        data.append(dict(A=np.asarray(a, float) * m, B=np.asarray(b, float) * m, M=m))
    return stats.summarize(*stats.bootstrap(lambda x: 100 * (x["A"] - x["B"]) / x["M"], data))


def combo(cells_per_seed, f):
    """Any statistic f(means) of several cells (means in points), hierarchical bootstrap."""
    return stats.summarize(*stats.bootstrap(f, cells_per_seed))


# --------------------------------------------------------------------------- E6


E6_ORDER = ["W4", "W4-attn", "W4-exp", "W4-pre", "W4-post", "N4", "W4-g64", "W4-g32"]


def analyze_e6(runs, f1):
    out, L = {}, []
    sites = list(runs[0]["sites"])
    conds = [c for c in E6_ORDER if c in runs[0]["sites"][sites[0]]["cond"]]
    L += ["## E6: where is the weight effect? (F2) and group size (F6)", "",
          f"Seeds {[r['seed'] for r in runs]}. Delta_T = I_BB - transfer IIA on pairs still both-correct under the condition; "
          "'pinned' holds routing at the intervention-matched BF16 routes. KL = mean last-token KL(BF16 || condition) on the "
          "test base prompts.", "",
          "I_BB recomputed from the saved subspaces, share of pairs identical to F1: "
          + ", ".join(f"{k} {min(r['sites'][k]['BB_matches_F1'] for r in runs):.4f}" for k in sites), "",
          "| site | condition | KL | acc | Delta_T free | Delta_T pinned | pinning recovers |", "|---|---|---|---|---|---|---|"]
    for k in sites:
        S = [r["sites"][k] for r in runs]
        o = out[k] = {}
        for c in conds:
            C = [s["cond"][c] for s in S]
            ok = [x["ok"] for x in C]
            free = masked([s["BB"] for s in S], [x["transfer"] for x in C], ok)
            pin = masked([s["BB"] for s in S], [x["pinned"] for x in C], ok)
            rec = masked([x["pinned"] for x in C], [x["transfer"] for x in C], ok)
            o[c] = dict(kl=float(np.mean([x["kl"] for x in C])), acc=float(np.mean([pts(x["ok"]) for x in C])),
                        n_min=int(min(sum(x["ok"]) for x in C)), delta_T=free, delta_T_pinned=pin, pin_recovery=rec)
            L.append(f"| {k} | {c} | {o[c]['kl']:.4f} | {o[c]['acc']:.1f} | {fmt(free)} | {fmt(pin)} | {fmt(rec)} |")
        # additivity and contrasts on the common pairs (both-correct under every condition used)
        def common(names):
            return [np.all([s["cond"][c]["ok"] for c in names], 0).astype(float) for s in S]

        def cells(names, which="transfer"):
            m = common(names)
            return [dict(BB=np.asarray(s["BB"], float) * mm, M=mm,
                         **{c: np.asarray(s["cond"][c][which], float) * mm for c in names}) for s, mm in zip(S, m)]

        if all(c in conds for c in ("W4", "W4-attn", "W4-exp")):
            d = lambda x, c: 100 * (x["BB"] - x[c]) / x["M"]
            o["additivity"] = combo(cells(["W4", "W4-attn", "W4-exp"]),
                                    lambda x: d(x, "W4-attn") + d(x, "W4-exp") - d(x, "W4"))
        if all(c in conds for c in ("W4-pre", "W4-post")):
            o["pre_minus_post"] = combo(cells(["W4-pre", "W4-post"]),
                                        lambda x: 100 * (x["W4-post"] - x["W4-pre"]) / x["M"])
        if all(c in conds for c in ("W4", "N4")):
            o["N4_minus_W4"] = combo(cells(["W4", "N4"]), lambda x: 100 * (x["W4"] - x["N4"]) / x["M"])
        for g in ("W4-g64", "W4-g32"):
            if g in conds:
                o[f"{g}_minus_W4"] = combo(cells(["W4", g]), lambda x, g=g: 100 * (x["W4"] - x[g]) / x["M"])
        # F1's W5 transfer drop on the same pairs, for the bracket W5 > W4-g32 > W4-g64 > W4-g128 ?
        if f1:
            F = {r["seed"]: r["sites"][k] for r in f1}
            w5 = [np.asarray(F[r["seed"]]["transfer"]["W5"], float) for r in runs]
            o["F1_delta_T_W5"] = masked([s["BB"] for s in S], w5, [np.ones(len(s["BB"])) for s in S])
    L += ["", "| site | attn + exp - all (additivity) | post minus pre (IIA) | N4 minus W4 (IIA) | g64 minus g128 | g32 minus g128 | F1 W5 Delta_T |",
          "|---|---|---|---|---|---|---|"]
    g = lambda o, n: fmt(o[n]) if n in o else "–"
    for k in sites:
        o = out[k]
        L.append(f"| {k} | {g(o, 'additivity')} | {g(o, 'pre_minus_post')} | {g(o, 'N4_minus_W4')} | {g(o, 'W4-g64_minus_W4')} | "
                 f"{g(o, 'W4-g32_minus_W4')} | {g(o, 'F1_delta_T_W5')} |")
    return out, L


# --------------------------------------------------------------------------- E5b-d


def analyze_e5(runs):
    out, L = {}, []
    sites = list(runs[0]["sites"])
    L += ["## E5b: index-only vs gate-weight pinning (F3)", "",
          "| site | bits | I_QQ | I_QB | I_QBg | I_BQ | I_BQg | E_w index-only | E_w gate | rho_pin index-only | rho_pin gate | QBg - QB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sites:
        S = [r["sites"][k] for r in runs]
        o = out[k] = dict(gate={}, forced={}, selective={})
        for b in S[0]["gate"]:
            G = [s["gate"][b] for s in S]
            idx = [dict(BB=s["BB"], QQ=g["QQ"], QB=g["QB"], BQ=g["BQ"]) for s, g in zip(S, G)]
            gate = [dict(BB=s["BB"], QQ=g["QQ"], QB=g["QBg"], BQ=g["BQg"]) for s, g in zip(S, G)]
            ti, tg = stats.two_by_two(idx), stats.two_by_two(gate)
            dq = stats.paired_diff([dict(a=g["QBg"], b=g["QB"]) for g in G], "a", "b")
            m = {c: float(np.mean([pts(g[c]) for g in G])) for c in ("QQ", "QB", "QBg", "BQ", "BQg")}
            o["gate"][b] = dict(means=m, index_only=ti, gate=tg, QBg_minus_QB=dq)
            r_ = lambda t: f"{t['rho_pin']['est']:.2f} [{t['rho_pin']['ci95'][0]:.2f}, {t['rho_pin']['ci95'][1]:.2f}]"
            L.append(f"| {k} | {b} | {m['QQ']:.1f} | {m['QB']:.1f} | {m['QBg']:.1f} | {m['BQ']:.1f} | {m['BQg']:.1f} | "
                     f"{fmt(ti['E_w'])} | {fmt(tg['E_w'])} | {r_(ti)} | {r_(tg)} | {fmt(dq)} |")
    doses = list(runs[0]["sites"][sites[0]]["forced"])
    L += ["", "## E5c: forced heavy flips on BF16 weights", "",
          "Rank r expert replaced by the rank-(k+1) expert at the first d downstream layers, positions S2..final. "
          f"Accuracy on the base prompts with the same swap; doses below {MIN_ACC:.0f}% accuracy are not tested (–).", "",
          "| site | " + " | ".join(doses) + " |", "|---|" + "---|" * len(doses)]
    for k in sites:
        S = [r["sites"][k] for r in runs]
        cells = []
        for d in doses:
            F = [s["forced"][d] for s in S]
            acc = float(np.mean([pts(f["acc"]) for f in F]))
            res = dict(acc=acc, iia=float(np.mean([pts(f["iia"]) for f in F])))
            if acc >= MIN_ACC:
                res["delta"] = masked([s["BB"] for s in S], [f["iia"] for f in F], [f["acc"] for f in F])
            out[k]["forced"][d] = res
            cells.append(f"acc {acc:.0f}, Δ {fmt(res['delta'])}" if "delta" in res else f"acc {acc:.0f}, –")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## E5d: selective pinning at W4 (rows with dropped gate mass > tau pinned to BF16)", "",
          "| site | tau | rows pinned (int) | IIA | IIA - QQ | QB - IIA |", "|---|---|---|---|---|---|"]
    for k in sites:
        S = [r["sites"][k] for r in runs]
        for tau in S[0]["selective"]:
            X = [s["selective"][tau] for s in S]
            G = [s["gate"]["W4"] for s in S]
            a = stats.paired_diff([dict(a=x["iia"], b=g["QQ"]) for x, g in zip(X, G)], "a", "b")
            b_ = stats.paired_diff([dict(a=g["QB"], b=x["iia"]) for x, g in zip(X, G)], "a", "b")
            frac = float(np.mean([x["frac_rows_pinned_int"] for x in X]))
            out[k]["selective"][tau] = dict(frac=frac, iia=float(np.mean([pts(x["iia"]) for x in X])), minus_QQ=a, QB_minus=b_)
            L.append(f"| {k} | {tau} | {100 * frac:.1f}% | {out[k]['selective'][tau]['iia']:.1f} | {fmt(a)} | {fmt(b_)} |")
    return out, L


# --------------------------------------------------------------------------- E7


def logit_irls(X, y, iters=50):
    """Logistic regression by IRLS; returns coefficients and Wald standard errors."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
    H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
    return beta, np.sqrt(np.diag(np.linalg.inv(H)))


def analyze_e7(f1):
    from math import erf, sqrt
    out, L = {}, []
    sites = list(f1[0]["sites"])
    L += ["## E7: flip mass Phi (F4)", "",
          "Logistic regression of y_QQ (transfer correct at W_b) on standardized Phi, standardized BF16 logit difference, "
          "template and seed dummies, on pairs with y_BB = 1, pooled over seeds; Wald 95% CI. H3 predicts a negative Phi "
          "coefficient. Then IIA of each 2x2 cell by quintile of Phi (W4).", "",
          "| site | bits | n | Phi coef (per SD) [95% CI] | p | logit-diff coef |", "|---|---|---|---|---|---|"]
    for k in sites:
        out[k] = {}
        for b in ("W4", "W3"):
            rows = []
            for r in f1:
                s = r["sites"][k]
                for i, (bb, qq) in enumerate(zip(s["cells"]["BB"], s["cells"][f"QQ_{b}"])):
                    if bb:
                        rows.append((qq, s["phi"][b][i], r["test_bf16_logit_diff"][i], r["test_templates"][i], r["seed"]))
            y = np.array([x[0] for x in rows], float)
            phi = np.array([x[1] for x in rows], float)
            ld = np.array([x[2] for x in rows], float)
            z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
            temps, seeds = sorted({x[3] for x in rows}), sorted({x[4] for x in rows})
            cols = [np.ones(len(y)), z(phi), z(ld)]
            cols += [np.array([x[3] == t for x in rows], float) for t in temps[1:]]
            cols += [np.array([x[4] == sd for x in rows], float) for sd in seeds[1:]]
            beta, se = logit_irls(np.stack(cols, 1), y)
            zc = beta[1] / se[1]
            p = 2 * (1 - 0.5 * (1 + erf(abs(zc) / sqrt(2))))
            out[k][b] = dict(n=len(y), phi_coef=float(beta[1]), phi_ci=(float(beta[1] - 1.96 * se[1]), float(beta[1] + 1.96 * se[1])),
                             p=float(p), logit_diff_coef=float(beta[2]))
            o = out[k][b]
            L.append(f"| {k} | {b} | {o['n']} | {o['phi_coef']:+.3f} [{o['phi_ci'][0]:+.3f}, {o['phi_ci'][1]:+.3f}] | {o['p']:.3g} | "
                     f"{o['logit_diff_coef']:+.3f} |")
    L += ["", "| site | cell | " + " | ".join(f"Q{q + 1}" for q in range(5)) + " |", "|---|---|" + "---|" * 5]
    for k in sites:
        phis = [np.asarray(r["sites"][k]["phi"]["W4"], float) for r in f1]
        edges = np.quantile(np.concatenate(phis), [0.2, 0.4, 0.6, 0.8])
        qs = [np.digitize(p, edges) for p in phis]
        out[k]["quintiles"] = {}
        for cell in ("BB", "BQ_W4", "QB_W4", "QQ_W4"):
            vals = []
            for q in range(5):
                num = sum(np.asarray(r["sites"][k]["cells"][cell], float)[qq == q].sum() for r, qq in zip(f1, qs))
                den = sum((qq == q).sum() for qq in qs)
                vals.append(100 * num / den)
            out[k]["quintiles"][cell] = vals
            L.append(f"| {k} | {cell} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    return out, L


# --------------------------------------------------------------------------- E8


def analyze_e8():
    out, L = {}, []
    f = os.path.join(RES, "e8_random_init.json")
    if os.path.exists(f):
        r = json.load(open(f))
        out["random_init"] = r
        sites = list(next(iter(r["init"].values()))["sites"])
        L += ["## E8: DAS on a randomly initialized OLMoE (F5)", "",
              "All pairs (no both-correct filter); best-of-K rank-8 DAS. Chance is about 50.", "",
              "| init seed | base accuracy | " + " | ".join(sites) + " |", "|---|---|" + "---|" * len(sites)]
        for i, v in r["init"].items():
            L.append(f"| {i} | {pts(v['acc_base']):.1f} | " + " | ".join(f"{pts(v['sites'][k]['iia']):.1f}" for k in sites) + " |")
    f = os.path.join(RES, f"e8_w4_{TAG}".rstrip("_") + ".json")
    if os.path.exists(f):
        r = json.load(open(f))
        sites = list(next(iter(r["seeds"].values())))
        agg = {k: {c: float(np.mean([pts(v[k][c]) for v in r["seeds"].values()])) for c in ("no_intervention", "random_subspace", "shuffled_labels")}
               for k in sites}
        out["w4"] = agg
        L += ["", "## E8: controls on W4 (mean over seeds)", "", "| site | no intervention | random subspace | shuffled labels |", "|---|---|---|---|"]
        for k in sites:
            a = agg[k]
            L.append(f"| {k} | {a['no_intervention']:.1f} | {a['random_subspace']:.1f} | {a['shuffled_labels']:.1f} |")
    return out, L


def main():
    f1 = load("e4_")
    out, L = {}, [f"# Final round: E5b-d, E6, E7, E8 (OLMoE-1B-7B)", "", f"Generated by `analyze_final.py` (prefix `{TAG}`).", ""]
    e6 = load("e6_")
    if e6:
        out["E6"], l = analyze_e6(e6, f1)
        L += l + [""]
    e5 = load("e5bcd_")
    if e5:
        out["E5bcd"], l = analyze_e5(e5)
        L += l + [""]
    if f1:
        out["E7"], l = analyze_e7(f1)
        L += l + [""]
    out["E8"], l = analyze_e8()
    L += l
    open(os.path.join(RES, f"{TAG}summary_extra.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(RES, f"{TAG}summary_extra.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
