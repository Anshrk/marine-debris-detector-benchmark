#!/usr/bin/env python3
"""Merge seed 0 + the seed runs (seeds 1, 2) into mean/std tables for the paper.

Put every results.csv that comes back from the seed notebooks in results/seeds_incoming/ (any file names, e.g.
shah_1_results.csv). Seed 0 is read from results/all_models_clean_split.csv (the FIRST_RUN row is ignored).
Writes results/seeds_summary.csv (mean, std, min, max per model) and prints a LaTeX table body.
Usage:  python3 scripts/aggregate_seeds.py
"""
import glob, os, sys, math
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cols = ["model", "seed", "val_P", "val_R", "val_mAP50", "test_P", "test_R", "test_mAP50", "train_minutes"]

seed0 = pd.read_csv(f"{ROOT}/results/all_models_clean_split.csv")
seed0 = seed0[~seed0["model"].str.contains("FIRST")]
seed0["model"] = seed0["model"].replace({"rtdetr-l": "rtdetr-l"})
frames = [seed0[cols]]
for f in sorted(glob.glob(f"{ROOT}/results/seeds_incoming/*.csv")):
    d = pd.read_csv(f)
    if "per_class" in os.path.basename(f) or "seed" not in d.columns: continue
    d["model"] = d["model"].str.replace(".pt", "", regex=False).replace({"rtdetr-l": "rtdetr-l", "rtdetr": "rtdetr-l"})
    frames.append(d[[c for c in cols if c in d.columns]])
allr = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["model", "seed"], keep="last")
n = allr.groupby("model")["seed"].nunique()
print("runs found per model (seeds):", dict(n))
g = allr.groupby("model")
metrics = ["val_mAP50", "test_P", "test_R", "test_mAP50", "train_minutes"]
out = pd.DataFrame({"n_seeds": g["seed"].nunique()})
for m in metrics:
    out[f"{m}_mean"] = g[m].mean(); out[f"{m}_std"] = g[m].std(ddof=1); out[f"{m}_min"] = g[m].min(); out[f"{m}_max"] = g[m].max()
out = out.sort_values("test_mAP50_mean", ascending=False)
out.round(4).to_csv(f"{ROOT}/results/seeds_summary.csv")
print(out[["n_seeds", "test_mAP50_mean", "test_mAP50_std", "test_mAP50_min", "test_mAP50_max"]].round(4).to_string())
names = {"rtdetr-l": "RT-DETR-l", "yolov9m": "YOLOv9m", "yolo26m": "YOLO26m", "yolov8m": "YOLOv8m", "yolo11m": "YOLO11m", "yolov10m": "YOLOv10m"}
f = lambda mean, std: f"{100*mean:.1f} $\\pm$ {100*(0 if math.isnan(std) else std):.1f}"
print("\n% LaTeX rows: Model & seeds & Val mAP50 & Test P & Test R & Test mAP50 (mean +- std, %)")
for m, r in out.iterrows():
    print(f"{names.get(m, m)} & {int(r['n_seeds'])} & {f(r['val_mAP50_mean'], r['val_mAP50_std'])} & {f(r['test_P_mean'], r['test_P_std'])} & {f(r['test_R_mean'], r['test_R_std'])} & {f(r['test_mAP50_mean'], r['test_mAP50_std'])} \\\\")
# is the ranking stable? difference between the best and worst model means vs the largest seed std
best, worst = out["test_mAP50_mean"].max(), out["test_mAP50_mean"].min()
print(f"\nspread of model means: {100*(best-worst):.1f} points; largest per-model std: {100*out['test_mAP50_std'].max():.1f} points")
