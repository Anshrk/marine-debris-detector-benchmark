#!/usr/bin/env python3
"""Robustness figure: mean mAP50 over 3 seeds per architecture (line + marker), shaded band = +-1 std over seeds.
Reads results/all18/robustness.csv; writes paper/fig_robustness.{pdf,png}."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = pd.read_csv("results/all18/robustness.csv"); r[["arch", "seed"]] = r.model.str.rsplit("_s", n=1, expand=True)
NAME = {"rtdetr-l": "RT-DETR-l", "yolov9m": "YOLOv9m", "yolo26m": "YOLO26m", "yolov8m": "YOLOv8m", "yolo11m": "YOLO11m", "yolov10m": "YOLOv10m"}
STYLE = {"rtdetr-l": ("#2a73d0", "o"), "yolov9m": ("#1b9e77", "s"), "yolo26m": ("#7570b3", "^"), "yolov8m": ("#e6a317", "D"), "yolo11m": ("#d6459b", "v"), "yolov10m": ("#555555", "P")}
PANELS = [("Blur (Gaussian, $\\sigma$ px)", ["clean", "blur_s1", "blur_s2", "blur_s4"], ["0", "1", "2", "4"]),
          ("Noise ($\\sigma$ of 255)", ["clean", "noise_s10", "noise_s20", "noise_s40"], ["0", "10", "20", "40"]),
          ("Haze (transmission $t$)", ["clean", "haze_t0.8", "haze_t0.6", "haze_t0.4"], ["1.0", "0.8", "0.6", "0.4"]),
          ("Red-light loss (R $\\times$ k)", ["clean", "red_x0.7", "red_x0.5", "red_x0.3"], ["1.0", "0.7", "0.5", "0.3"])]
fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.35), dpi=300, sharey=True)
for ax, (title, conds, labels) in zip(axs, PANELS):
    for a, (col, mk) in STYLE.items():
        g = r[r.arch == a].groupby("condition").mAP50.agg(["mean", "std"]).loc[conds] * 100
        x = range(len(conds))
        ax.fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=.13, linewidth=0)
        ax.plot(x, g["mean"], color=col, marker=mk, ms=3.2, lw=1.1, label=NAME[a])
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6.5); ax.set_title(title, fontsize=7, pad=3)
    ax.grid(axis="y", color="#e3e3e0", lw=.5); ax.tick_params(axis="y", labelsize=6.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("mAP50 (%)", fontsize=7); axs[0].set_ylim(0, 100)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1), pad=0.4)
fig.savefig("paper/fig_robustness.pdf"); fig.savefig("paper/fig_robustness.png")
