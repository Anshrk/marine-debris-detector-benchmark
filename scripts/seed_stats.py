#!/usr/bin/env python3
"""Welch t-tests between models on the 3-seed test mAP50 (plus Holm correction) and t-based 95% CIs of the seed means.
Input: results/seeds_all_runs.csv   Output: results/seed_pairwise.csv, results/seed_means_ci.csv (and a printout)."""
import math, itertools, numpy as np, pandas as pd
d = pd.read_csv("results/seeds_all_runs.csv")
order = d.groupby("model").test_mAP50.mean().sort_values(ascending=False).index.tolist()
def tcdf(t, df):
    xs = np.linspace(-200, t, 800001)
    pdf = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2)) * (1 + xs ** 2 / df) ** (-(df + 1) / 2)
    return float(np.trapezoid(pdf, xs))
rows = []
for a, b in itertools.combinations(order, 2):
    xa = d[d.model == a].test_mAP50.values * 100; xb = d[d.model == b].test_mAP50.values * 100
    va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
    t = (xa.mean() - xb.mean()) / math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(xa) - 1) + vb ** 2 / (len(xb) - 1))
    rows.append(dict(a=a, b=b, diff=xa.mean() - xb.mean(), t=t, df=df, p=2 * (1 - tcdf(abs(t), df))))
r = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
m = len(r); adj = []; run = 0.0
for i, p in enumerate(r.p):                      # Holm step-down
    run = max(run, min(1.0, (m - i) * p)); adj.append(run)
r["p_holm"] = adj
r.round(4).to_csv("results/seed_pairwise.csv", index=False)
print(r.round(3).to_string(index=False))
ci = []
for mname in order:
    x = d[d.model == mname].test_mAP50.values * 100; n = len(x); tcrit = 4.303 if n == 3 else 2.0
    h = tcrit * x.std(ddof=1) / math.sqrt(n); ci.append(dict(model=mname, mean=x.mean(), ci_low=x.mean() - h, ci_high=x.mean() + h, n=n))
pd.DataFrame(ci).round(2).to_csv("results/seed_means_ci.csv", index=False)
print(pd.DataFrame(ci).round(1).to_string(index=False))
