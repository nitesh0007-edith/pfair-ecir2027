"""Compute every number in the paper from the run JSONs written by run_sweep.py.

    python scripts/make_tables.py --root results

Expected layout under --root (create it with the commands in README.md):
    lambda_sweep/<ds>/   merit re-ranker, both backbones           (Tables 1-2, Fig. 2)
    parity/<ds>/         parity re-ranker, both backbones          (Tables 1-2)
    beta0p05|beta0p2|beta0p4/<ds>/  provider-aware backbone        (robustness)
    os0|os0p5/<ds>/      oversampling exponent 0 / 0.5              (robustness)
    pool/<ds>/           pool N=500, graph k=64                     (robustness)
Missing directories are skipped. Statistics: paired over 10 seeds, two-sided Wilcoxon.
"""
import argparse, glob, json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = [42, 7, 123, 17, 99, 31, 55, 88, 13, 200]
LAMS = [0.0, 0.5, 1.5, 3.0, 6.0, 12.0]
DS = ["amazon", "bx", "lastfm", "beer", "kuairec"]
G = "provider_gini_all"


def load(root, ds):
    """(backbone, lambda) -> seed -> metrics. Also reads older run files that name the standard
    backbone "vanilla" and keep provider-Gini over all providers in <root>/_allgini.json."""
    d = defaultdict(dict)
    cache_f = Path(root) / "_allgini.json"
    cache = json.load(open(cache_f)).get(ds, {}) if cache_f.exists() else {}
    for f in glob.glob(str(Path(root) / ds / "*.json")):
        if f.endswith(".exposure.json"):
            continue
        r = json.load(open(f)); m = dict(r["metrics"])
        if G not in m:
            m[G] = cache[Path(f).stem]["gini_all"]
        bb = "standard" if r["backbone"] == "vanilla" else r["backbone"]
        d[(bb, r["lambda"])][r["seed"]] = m
    return d


def arr(d, key, m):
    return np.array([d[key][s][m] for s in SEEDS])


def wil(a, b):
    return stats.wilcoxon(b, a).pvalue if np.any(b - a != 0) else 1.0


def stars(p):
    return "**" if p <= .01 else "*" if p < .05 else " ns"


def diff(x, y, m):
    p, v = wil(x, y), (y - x).mean()
    if m == G:
        return f"{v:+.3f}{stars(p)}"
    if m == "ndcg10":
        return f"{100 * v / x.mean():+.1f}%{stars(p)}"
    return f"{100 * v:+.1f}{stars(p)}"


def tuned(d_std, d_fair):
    """+training minus standard re-ranked at the smallest lambda whose provider-Gini is
    not significantly above training's (Table 2, right)."""
    g_tr = arr(d_fair, ("fair", 0.0), G)
    lstar = next((l for l in LAMS[1:] if arr(d_std, ("standard", l), G).mean() <= g_tr.mean()
                  or wil(g_tr, arr(d_std, ("standard", l), G)) >= .05), None)
    l = lstar if lstar is not None else LAMS[-1]
    o = [diff(arr(d_std, ("standard", l), m), arr(d_fair, ("fair", 0.0), m), m)
         for m in [G, "ndcg10", "provider_coverage"]]
    return (f"lambda*={l:g}" if lstar is not None else "not reached (12)") + "  dGini {} dNDCG {} dCov {}".format(*o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    root = Path(ap.parse_args().root)
    L, P = root / "lambda_sweep", root / "parity"
    have_p = P.exists()

    print("== Table 1 (lambda=1.5): NDCG  pGini(all)  Entropy  Cov%")
    for ds in DS:
        d = load(L, ds); dp = load(P, ds) if have_p else None
        rows = [("Standard", d, ("standard", 0.0)), ("+training", d, ("fair", 0.0)),
                ("+re-rank (M)", d, ("standard", 1.5)), ("Hybrid (M)", d, ("fair", 1.5))]
        if have_p:
            rows += [("+re-rank (P)", dp, ("standard", 1.5)), ("Hybrid (P)", dp, ("fair", 1.5))]
        for n, dd, k in rows:
            print(f"  {ds:8s} {n:13s} {arr(dd,k,'ndcg10').mean():.4f}  {arr(dd,k,G).mean():.3f}  "
                  f"{arr(dd,k,'norm_entropy').mean():.3f}  {100*arr(dd,k,'provider_coverage').mean():5.1f}")

    print("\n== Table 2: paired dGini | training vs re-ranking tuned to equal fairness")
    for ds in DS:
        d = load(L, ds)
        print(f"  {ds:8s} Std->train {diff(arr(d,('standard',0.0),G), arr(d,('fair',0.0),G), G)}")
        for tgt, dd in [("M", d)] + ([("P", load(P, ds))] if have_p else []):
            a = diff(arr(dd, ("standard", 0.0), G), arr(dd, ("standard", 1.5), G), G)
            b = diff(arr(dd, ("standard", 1.5), G), arr(dd, ("fair", 1.5), G), G)
            print(f"  {ds:8s} {tgt}: Std->re-rank {a}  Re-rank->hyb {b} | {tuned(dd, d)}")

    print("\n== Fig. 2 points (pGini, NDCG x1e3) per lambda, merit target")
    for ds in DS:
        d = load(L, ds)
        for bb in ["standard", "fair"]:
            print(f"  {ds} {bb}: " + " ".join(
                f"({arr(d,(bb,l),G).mean():.3f},{1000*arr(d,(bb,l),'ndcg10').mean():.2f})" for l in LAMS))

    for name, dirs in [("beta", ["beta0p05", "beta0p2", "beta0p4"]), ("oversampling", ["os0", "os0p5"])]:
        if not any((root / x).exists() for x in dirs):
            continue
        print(f"\n== Robustness: {name} (provider-aware backbone, no re-ranking) | tuned merit re-ranking")
        for ds in DS:
            d0 = load(L, ds)
            for x in dirs:
                d = load(root / x, ds)
                if len(d.get(("fair", 0.0), {})) < 10:
                    continue
                k = ("fair", 0.0)
                print(f"  {ds:8s} {x:9s} NDCG={arr(d,k,'ndcg10').mean():.4f} pGini={arr(d,k,G).mean():.3f} "
                      f"Cov={100*arr(d,k,'provider_coverage').mean():.1f} | {tuned(d0, d)}")

    if (root / "pool").exists():
        print("\n== Robustness: wider pool (N=500, k=64) vs default, coverage %")
        for ds in DS:
            dp, d0 = load(root / "pool", ds), load(L, ds)
            for bb in ["standard", "fair"]:
                for l in [1.5, 12.0]:
                    if len(dp.get((bb, l), {})) == 10:
                        print(f"  {ds:6s} {bb:8s} lam={l:<4} {100*arr(d0,(bb,l),'provider_coverage').mean():.1f}"
                              f" -> {100*arr(dp,(bb,l),'provider_coverage').mean():.1f}")


if __name__ == "__main__":
    main()
