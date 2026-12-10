#!/usr/bin/env python3
"""Summaries of notebook J (18 weights = 6 architectures x 3 seeds): robustness, CIs, cost, leakage effect, per-class.
Input: results/all18/*.csv   Output: results/all18/summary_*.csv and a printout used for the paper."""
import pandas as pd, numpy as np
D = "results/all18/"
NAME = {"rtdetr-l": "RT-DETR-l", "yolo26m": "YOLO26m", "yolov9m": "YOLOv9m", "yolov8m": "YOLOv8m", "yolo11m": "YOLO11m", "yolov10m": "YOLOv10m"}
split = lambda s: s.str.rsplit("_s", n=1, expand=True)
# ---- robustness
r = pd.read_csv(D + "robustness.csv"); r[["arch", "seed"]] = split(r.model); r["seed"] = r.seed.astype(int)
conds = ["clean", "blur_s1", "blur_s2", "blur_s4", "noise_s10", "noise_s20", "noise_s40", "haze_t0.8", "haze_t0.6", "haze_t0.4", "red_x0.7", "red_x0.5", "red_x0.3"]
g = r.groupby(["arch", "condition"]).mAP50.agg(["mean", "std", "min", "max"]).reset_index()
g.round(4).to_csv(D + "summary_robustness.csv", index=False)
piv = g.pivot(index="arch", columns="condition", values="mean")[conds] * 100
order = piv["clean"].sort_values(ascending=False).index
print("mean mAP50 (%) over 3 seeds:\n", piv.loc[order].round(1).to_string())
sd = g.pivot(index="arch", columns="condition", values="std")[conds] * 100
print("\nstd over seeds:\n", sd.loc[order].round(1).to_string())
print("\nspread (best minus worst architecture mean) per condition:\n", (piv.max() - piv.min()).round(1).to_string())
# does RT-DETR-l's lead hold seed by seed? (min over its seeds vs max over each other architecture's seeds)
print("\nRT-DETR-l worst seed minus best seed of the best other architecture, per condition (positive = clear lead):")
for c in ["noise_s10", "noise_s20", "blur_s2", "blur_s4", "haze_t0.4", "red_x0.3"]:
    x = g[g.condition == c].set_index("arch"); rt = x.loc["rtdetr-l", "min"]; oth = x.drop("rtdetr-l")["max"].max()
    print(f"  {c:10s} {100*(rt-oth):+5.1f}   (RT-DETR-l min {100*rt:.1f}, best other max {100*oth:.1f})")
# ---- bootstrap CI widths
b = pd.read_csv(D + "bootstrap_ci.csv"); b[["arch", "seed"]] = split(b.model); b["width"] = (b.ci95_high - b.ci95_low) * 100
print("\nbootstrap CI width (points): mean %.1f, min %.1f, max %.1f over 18 models" % (b.width.mean(), b.width.min(), b.width.max()))
pw = pd.read_csv(D + "pairwise_diff.csv"); print("pairs whose 95% CI excludes 0 (seed-level, 153 pairs):", int(pw.CI_excludes_0.sum()))
# ---- cost
import os
c = pd.concat([pd.read_csv(D + "cost.csv")] + ([pd.read_csv(D + "cost_run2_ansh.csv")] if os.path.exists(D + "cost_run2_ansh.csv") else []))   # two J runs on different Kaggle machines
c[["arch", "seed"]] = split(c.model)
cc = c.groupby("arch").agg(params_M=("params_M", "first"), GFLOPs=("GFLOPs", "first"), lat=("latency_ms_batch1", "mean"), lat_sd=("latency_ms_batch1", "std")).loc[order]
cc.round(1).to_csv(D + "summary_cost.csv"); print("\ncost:\n", cc.round(1).to_string())
# ---- leakage effect (mAP50 on test images without a near-duplicate, minus all test images)
l = pd.read_csv(D + "leakage_effect.csv"); l[["arch", "seed"]] = split(l.model)
l["d95"] = (l["mAP50_below_0.95"] - l.mAP50_all) * 100; l["d90"] = (l["mAP50_below_0.9"] - l.mAP50_all) * 100
print("\nleakage effect (points), over 18 models: SSIM<0.95 range %.1f..%.1f mean %.2f | SSIM<0.90 range %.1f..%.1f mean %.2f" % (l.d95.min(), l.d95.max(), l.d95.mean(), l.d90.min(), l.d90.max(), l.d90.mean()))
print("n images kept: <0.95 =", int(l["n_below_0.95"].iloc[0]), " <0.90 =", int(l["n_below_0.9"].iloc[0]))
# ---- per-class (mean over seeds)
p = pd.read_csv(D + "per_class_all.csv"); p[["arch", "seed"]] = split(p.model)
pc = p.groupby(["class", "arch"]).AP50.mean().unstack()[list(order)] * 100
pc.round(1).to_csv(D + "summary_per_class.csv"); print("\nper-class AP50 (%) mean of 3 seeds:\n", pc.round(1).to_string())
