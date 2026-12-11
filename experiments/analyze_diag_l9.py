"""Summary of diag_l9.py (CPU): per site and swap condition, pooled over seeds.

    python analyze_diag_l9.py   -> results/diag_l9_summary.md

dIIA = IIA(cond) - IIA(none). Since LD_int = LD_base - shift, the change of the intervened output splits exactly into
dLD_base (the swap changes the model's own preference for IO, also without intervention) and -dshift (the swap changes
how far the intervention moves the output). Intervals: 95% bootstrap over seeds then pairs (2,000 resamples).
"""

import glob
import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(__file__), "results")
rng = np.random.default_rng(0)


def boot(fn, groups, n=2000):
    """fn maps a list of per-seed index arrays to a scalar; hierarchical resampling."""
    est = fn([np.arange(len(g)) for g in groups])
    vals = []
    for _ in range(n):
        seeds = rng.integers(0, len(groups), len(groups))
        vals.append(fn([rng.integers(0, len(groups[s]), len(groups[s])) for s in seeds], seeds))
    return est, np.percentile(vals, [2.5, 97.5])


def main():
    files = sorted(glob.glob(os.path.join(RES, "diag_l9_seed*.json")))
    D = [json.load(open(f)) for f in files]
    lines = [f"# Diagnostic of the L9 anomaly (E5c), {len(D)} seeds\n",
             "Top-1 expert replaced by the rank-9 expert at one layer m after the site (or all), positions S2..final, BF16. "
             "LD = logit(IO) - logit(S); shift = LD_base - LD_int; ret = retention of the written value in the site subspace "
             "(1 = unchanged by later layers). Points; intervals 95% hierarchical bootstrap.\n",
             "| site | cond | IIA | dIIA | dLD_base | dshift | dLD_int | ret at m: none / cond | ret at final layer |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key in D[0]["sites"]:
        conds = list(D[0]["sites"][key]["conds"])
        A = {c: [(np.array(d["sites"][key]["conds"][c]["ld_base"]), np.array(d["sites"][key]["conds"][c]["ld_int"])) for d in D] for c in conds}
        for c in conds:
            def stat(kind):
                def fn(idx, seeds=None):
                    seeds = range(len(D)) if seeds is None else seeds
                    out = []
                    for s, ix in zip(seeds, idx):
                        b0, i0 = A["none"][s][0][ix], A["none"][s][1][ix]
                        b1, i1 = A[c][s][0][ix], A[c][s][1][ix]
                        sh0, sh1 = b0 - i0, b1 - i1
                        if kind == "iia":
                            out.append(np.mean(i1 < 0))
                        elif kind == "d":
                            out.append(np.mean(i1 < 0) - np.mean(i0 < 0))
                        elif kind == "dbase":
                            out.append(np.mean(b1 - b0))
                        elif kind == "dshift":
                            out.append(np.mean(sh1 - sh0))
                        else:
                            out.append(np.mean(i1 - i0))
                    return (100 if kind in ("iia", "d") else 1) * np.mean(out)
                return fn
            groups = [A[c][s][0] for s in range(len(D))]
            iia = stat("iia")([np.arange(len(g)) for g in groups])
            cells = [f"{iia:.1f}"]
            for kind in ("d", "dbase", "dshift", "dint"):
                if c == "none":
                    cells.append("–")
                    continue
                e, (lo, hi) = boot(stat(kind), groups)
                f = ".1f" if kind == "d" else ".2f"
                cells.append(f"{e:+{f}} [{lo:+{f}}, {hi:+{f}}]")
            if c == "none":
                ldb = np.mean([A[c][s][0].mean() for s in range(len(D))])
                sh = np.mean([(A[c][s][0] - A[c][s][1]).mean() for s in range(len(D))])
                cells[1] = f"LD_base {ldb:.2f}, shift {sh:.2f}"
            rets = [d["sites"][key]["conds"][c]["retention"] for d in D]
            r0 = [d["sites"][key]["conds"]["none"]["retention"] for d in D]
            m = c[1:] if c.startswith("m") else None
            last = max(rets[0], key=int)
            ret_m = f"{np.mean([r[m] for r in r0]):.2f} / {np.mean([r[m] for r in rets]):.2f}" if m else "–"
            if c == "none":
                cells = [cells[0], cells[1], "", "", ""]
            lines.append(f"| {key} | {c} | " + " | ".join(cells) + f" | {ret_m} | {np.mean([r[last] for r in rets]):.2f} |")
    lines += ["", "## Most frequent top-1 experts at the first layers after the site (intervened run, share of S2..final tokens; mean over seeds)", ""]
    for key in D[0]["sites"]:
        for m in D[0]["sites"][key]["top1"]:
            agg = {}
            for d in D:
                for e, sh in d["sites"][key]["top1"][m]:
                    agg[e] = agg.get(e, 0) + sh / len(D)
            top = sorted(agg.items(), key=lambda t: -t[1])[:3]
            mass = np.mean([d["sites"][key]["top1_mass"][m] for d in D])
            lines.append(f"- {key}, layer {m}: " + ", ".join(f"E{e} {v:.0%}" for e, v in top) + f"; mean top-1 gate {mass:.3f}")
    out = os.path.join(RES, "diag_l9_summary.md")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
