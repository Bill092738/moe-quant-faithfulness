"""S4 statistics for the per-pair outcomes y_c(x) in {0, 1} (CPU only).

Implements the protocol of the experiment plan (Sec. 1, "Statistical protocol" and Table 2):
  * paired bootstrap, 95% CI, 10,000 resamples, resampling pairs within seeds and then seeds
  * McNemar's exact test on the discordant pairs of one paired comparison
  * TOST equivalence with a +-2 point margin (equivalent iff the 90% bootstrap CI lies inside)
  * Holm correction over a family of tests (3 sites x 2 bit-widths)
  * the decision rules of H1, H2, H2' and H3: "supported" / "refuted" / "inconclusive"

All effects are in percentage points (IIA or accuracy x 100). Inputs are per seed: one 0/1 array
per condition ("cell"), all arrays of a seed over the same pairs in the same order (paired design).

    python stats.py --selftest

The adapter from the E4/E5 result files to these inputs is written once their format is fixed.
"""

import math

import numpy as np

N_BOOT = 10_000
MARGIN = 2.0  # equivalence margin, points
ALPHA = 0.05


# --------------------------------------------------------------------------- bootstrap


def _as_seeds(data):
    """data: [ {cell: array[n_s]} per seed ] -> list of (names, matrix[n_s, n_cells])."""
    names = sorted(data[0])
    mats = []
    for d in data:
        assert sorted(d) == names, "every seed needs the same cells"
        m = np.stack([np.asarray(d[c], dtype=float) for c in names], 1)
        assert m.ndim == 2 and len(m) > 0
        mats.append(m)
    return names, mats


def bootstrap(stat, data, n_boot=N_BOOT, seed=0, resample_seeds=True):
    """Paired hierarchical bootstrap of stat(means) where means = {cell: pooled mean in points}.

    data: list over seeds of {cell: 0/1 array over the same pairs}. Each resample draws seeds with
    replacement (if resample_seeds and there is more than one), then pairs with replacement within
    each drawn seed, and pools the drawn pairs. Returns the point estimate and the bootstrap draws.
    """
    names, mats = _as_seeds(data)
    rng = np.random.default_rng(seed)
    S = len(mats)
    # per seed and resample: sums of each cell over the resampled pairs
    sums = np.stack([rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=n_boot) @ m for m in mats])
    ns = np.array([len(m) for m in mats], dtype=float)
    pick = rng.integers(0, S, size=(n_boot, S)) if resample_seeds and S > 1 else np.tile(np.arange(S), (n_boot, 1))
    tot = sums[pick, np.arange(n_boot)[:, None]].sum(1)  # [n_boot, n_cells]
    den = ns[pick].sum(1)[:, None]
    boot_means = 100 * tot / den
    full = 100 * np.concatenate(mats).mean(0)
    point = stat(dict(zip(names, full)))
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = np.array([stat(dict(zip(names, row))) for row in boot_means], dtype=float)
    return point, draws


def summarize(point, draws, margin=MARGIN):
    """Point estimate, 95% CI, two-sided bootstrap p for != 0, and TOST equivalence at +-margin."""
    d = draws[np.isfinite(draws)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    lo90, hi90 = np.percentile(d, [5, 95])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    p_tost = max((d <= -margin).mean(), (d >= margin).mean())
    return dict(est=float(point), ci95=(float(lo), float(hi)), p=float(p),
                excludes_0=bool(lo > 0 or hi < 0), ci90=(float(lo90), float(hi90)),
                equivalent=bool(-margin < lo90 and hi90 < margin), p_tost=float(p_tost),
                n_boot_finite=int(len(d)))


def paired_diff(data, a, b, **kw):
    """Mean of cell a minus mean of cell b, in points (e.g. Delta_T = I_BB - I_QQ)."""
    return summarize(*bootstrap(lambda m: m[a] - m[b], data, **kw))


# 2x2 design of Sec. 1: cells BB, BQ, QB, QQ (weights, routes)
def E_r(m):
    return 0.5 * ((m["BQ"] - m["BB"]) + (m["QQ"] - m["QB"]))


def E_w(m):
    return 0.5 * ((m["QB"] - m["BB"]) + (m["QQ"] - m["BQ"]))


def E_wr(m):
    return (m["QQ"] - m["QB"]) - (m["BQ"] - m["BB"])


def rho_pin(m):
    """Share of the transfer drop recovered by pinning; a ratio, so not in points."""
    return (m["QB"] - m["QQ"]) / (m["BB"] - m["QQ"])


def two_by_two(data, **kw):
    out = {f.__name__: summarize(*bootstrap(f, data, **kw)) for f in (E_r, E_w, E_wr)}
    point, draws = bootstrap(rho_pin, data, **kw)
    d = draws[np.isfinite(draws)]
    # undefined (0/0) in every resample when the transfer drop is exactly 0, e.g. smoke tests
    ci = tuple(float(x) for x in np.percentile(d, [2.5, 97.5])) if len(d) else (float("nan"), float("nan"))
    out["rho_pin"] = dict(est=float(point), ci95=ci)
    return out


# --------------------------------------------------------------------------- tests


def mcnemar_exact(ya, yb):
    """Exact two-sided McNemar test of one paired comparison (one site, one seed)."""
    ya, yb = np.asarray(ya, dtype=bool), np.asarray(yb, dtype=bool)
    b, c = int((ya & ~yb).sum()), int((~ya & yb).sum())
    n = b + c
    if n == 0:
        return dict(b=b, c=c, p=1.0)
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return dict(b=b, c=c, p=min(1.0, 2 * tail))


def holm(pvals):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- decision rules (Table 2)


def verdict_h1(sites):
    """sites: per site {"delta_T": summarize(...), "delta_acc": points, "p_holm": adjusted p}, one bit-width.

    Supported: |Delta_acc| <= 1 and Delta_T >= 3 with CI excluding 0 (and Holm p < alpha) at >= 2 of 3 sites.
    Refuted: Delta_T equivalent to 0 within +-2 at all sites.
    """
    hit = [abs(s["delta_acc"]) <= 1 and s["delta_T"]["est"] >= 3 and s["delta_T"]["excludes_0"]
           and s.get("p_holm", 0) < ALPHA for s in sites]
    if sum(hit) >= 2:
        return "supported"
    if all(s["delta_T"]["equivalent"] for s in sites):
        return "refuted"
    return "inconclusive"


def verdict_h2(tbt):
    """Supported: E_r < 0 with CI excluding 0 and rho_pin >= 0.5. Refuted: E_r equivalent to 0 and rho_pin <= 0.2."""
    er, rho = tbt["E_r"], tbt["rho_pin"]["est"]
    if er["est"] < 0 and er["excludes_0"] and rho >= 0.5:
        return "supported"
    if er["equivalent"] and rho <= 0.2:
        return "refuted"
    return "inconclusive"


def verdict_h2_prime(tbt):
    """Supported: E_w < 0 with CI excluding 0 and E_r equivalent to 0. Refuted: E_w equivalent to 0."""
    ew, er = tbt["E_w"], tbt["E_r"]
    if ew["est"] < 0 and ew["excludes_0"] and er["equivalent"]:
        return "supported"
    if ew["equivalent"]:
        return "refuted"
    return "inconclusive"


def verdict_h3(top_minus_aggregate, quintiles_minus_aggregate):
    """Supported: top-quintile transfer IIA >= 10 pts below the aggregate, CI excluding 0.
    Refuted: every quintile within +-2 pts of the aggregate (equivalence)."""
    t = top_minus_aggregate
    if t["est"] <= -10 and t["excludes_0"]:
        return "supported"
    if all(q["equivalent"] for q in quintiles_minus_aggregate):
        return "refuted"
    return "inconclusive"


# --------------------------------------------------------------------------- self-test


def _paired(rng, n, p_a, p_b, discord=0.15):
    """Paired 0/1 outcomes with marginal rates p_a, p_b and roughly `discord` discordant pairs."""
    u = rng.random(n)
    ya = u < p_a
    # flip a share of pairs to create the target marginal of b while keeping pairs correlated
    yb = ya.copy()
    k = int(round(n * discord / 2))
    d = p_a - p_b
    idx = rng.permutation(n)
    ones, zeros = idx[ya[idx]], idx[~ya[idx]]
    n10 = max(0, int(round(k + n * d / 2)))
    n01 = max(0, int(round(k - n * d / 2)))
    yb[ones[:n10]] = False
    yb[zeros[:n01]] = True
    return ya.astype(int), yb.astype(int)


def selftest():
    rng = np.random.default_rng(0)
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

    # McNemar against scipy's exact binomial test
    try:
        from scipy.stats import binomtest

        for b, c in ((10, 3), (0, 7), (25, 25), (40, 18)):
            ya = np.r_[np.ones(b), np.zeros(c), np.ones(5)]
            yb = np.r_[np.zeros(b), np.ones(c), np.ones(5)]
            ref = binomtest(min(b, c), b + c, 0.5).pvalue
            check(f"McNemar b={b} c={c}", abs(mcnemar_exact(ya, yb)["p"] - ref) < 1e-12, f"{mcnemar_exact(ya, yb)['p']:.6f}")
    except ImportError:
        print("[SKIP] scipy not available")

    # Holm, textbook example
    adj = holm([0.01, 0.04, 0.03, 0.005])
    check("Holm", np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), adj)

    # a true 5-point drop over 3 seeds x 1000 pairs: CI covers 5, excludes 0, not equivalent
    data = [dict(zip(("BB", "QQ"), _paired(rng, 1000, 0.80, 0.75))) for _ in range(3)]
    r = paired_diff(data, "BB", "QQ", n_boot=4000)
    check("5-pt drop detected", r["excludes_0"] and r["ci95"][0] < 5 < r["ci95"][1] and not r["equivalent"],
          f"est {r['est']:.2f} CI {r['ci95'][0]:.2f}..{r['ci95'][1]:.2f}")

    # no drop, many pairs: equivalent within +-2
    data = [dict(zip(("BB", "QQ"), _paired(rng, 5000, 0.80, 0.80))) for _ in range(3)]
    r = paired_diff(data, "BB", "QQ", n_boot=4000, resample_seeds=False)
    check("null is equivalent", r["equivalent"] and not r["excludes_0"],
          f"est {r['est']:.2f} CI90 {r['ci90'][0]:.2f}..{r['ci90'][1]:.2f}")

    # coverage: outcomes drawn independently per pair (P(10) = 9%, P(01) = 6%, true diff 3 pts);
    # about 95% of the pair-level 95% CIs should contain 3
    hits, reps = 0, 300
    for _ in range(reps):
        u = rng.random(600)
        ya = (u < 0.80).astype(int)
        yb = ya.copy()
        yb[(u < 0.80) & (rng.random(600) < 0.09 / 0.80)] = 0
        yb[(u >= 0.80) & (rng.random(600) < 0.06 / 0.20)] = 1
        r = paired_diff([dict(BB=ya, QQ=yb)], "BB", "QQ", n_boot=1000, seed=int(rng.integers(1 << 30)))
        hits += r["ci95"][0] <= 3.0 <= r["ci95"][1]
    check("95% CI coverage", 0.91 <= hits / reps <= 0.99, f"{hits}/{reps}")

    # 2x2: pure weight effect (H2') -> E_w ~ -8, E_r ~ 0, rho_pin ~ 0
    data = []
    for _ in range(3):
        bb, qb = _paired(rng, 3000, 0.85, 0.77)
        data.append(dict(BB=bb, BQ=bb, QB=qb, QQ=qb))
    t = two_by_two(data, n_boot=2000, resample_seeds=False)
    check("2x2 pure weight effect", abs(t["E_w"]["est"] + 8) < 1.5 and t["E_r"]["est"] == 0
          and verdict_h2_prime(t) == "supported" and verdict_h2(t) == "refuted",
          f"E_w {t['E_w']['est']:.2f} E_r {t['E_r']['est']:.2f} rho {t['rho_pin']['est']:.2f}")

    # 2x2: pure routing effect (H2) -> E_r ~ -8, rho_pin ~ 1
    data = []
    for _ in range(3):
        bb, bq = _paired(rng, 3000, 0.85, 0.77)
        data.append(dict(BB=bb, QB=bb, BQ=bq, QQ=bq))
    t = two_by_two(data, n_boot=2000, resample_seeds=False)
    check("2x2 pure routing effect", verdict_h2(t) == "supported" and abs(t["rho_pin"]["est"] - 1) < 1e-9,
          f"E_r {t['E_r']['est']:.2f} rho {t['rho_pin']['est']:.2f}")

    # H1 rule
    big = dict(est=5.0, excludes_0=True, equivalent=False)
    null = dict(est=0.3, excludes_0=False, equivalent=True)
    check("H1 rule", verdict_h1([dict(delta_T=big, delta_acc=0.2, p_holm=0.01)] * 2 + [dict(delta_T=null, delta_acc=0)])
          == "supported" and verdict_h1([dict(delta_T=null, delta_acc=0)] * 3) == "refuted"
          and verdict_h1([dict(delta_T=big, delta_acc=3.0, p_holm=0.01)] * 3) == "inconclusive")
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
