#!/usr/bin/env python3
"""Fig. (mAP50 per model): mean over seeds as the large marker, each seed as a small dot.
Reads results/seeds_all_runs.csv (written by scripts/aggregate_seeds.py + the seed-0 table); writes paper/fig_map50_models.{pdf,png}."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pd.read_csv("results/seeds_all_runs.csv")
names = {"rtdetr-l": "RT-DETR-l", "yolo26m": "YOLO26m", "yolov9m": "YOLOv9m", "yolov8m": "YOLOv8m", "yolo11m": "YOLO11m", "yolov10m": "YOLOv10m"}
order = d.groupby("model").test_mAP50.mean().sort_values(ascending=False).index.tolist()
BLUE, ORANGE, GREY, TXT = "#2a73d0", "#e8663a", "#b9b9b2", "#33414f"
fig, ax = plt.subplots(figsize=(3.45, 2.7), dpi=300)
for i, m in enumerate(order):
    y = len(order) - 1 - i
    x = d[d.model == m]
    v, t = 100 * x.val_mAP50, 100 * x.test_mAP50
    ax.plot([t.mean(), v.mean()], [y, y], color=GREY, lw=1.2, zorder=1)
    ax.scatter(v, [y] * len(v), s=6, color=BLUE, alpha=.45, zorder=2, linewidths=0)
    ax.scatter(t, [y] * len(t), s=6, color=ORANGE, alpha=.45, marker="D", zorder=2, linewidths=0)
    ax.scatter([v.mean()], [y], s=34, color=BLUE, zorder=3, label="Validation (961 images)" if i == 0 else None)
    ax.scatter([t.mean()], [y], s=30, color=ORANGE, marker="D", zorder=3, label="Test (473 images)" if i == 0 else None)
    ax.text(max(v.max(), t.max()) + 0.35, y, f"{t.mean():.1f}", va="center", fontsize=6.5, color=TXT)
ax.set_yticks(range(len(order))); ax.set_yticklabels([names[m] for m in order][::-1], fontsize=7, color=TXT)
ax.set_xlim(82.5, 98.5); ax.set_xlabel("mAP50 (%), mean of 3 seeds (small marks: single seeds)", fontsize=6.5, color=TXT)
ax.tick_params(axis="x", labelsize=6.5, colors=TXT); ax.grid(axis="x", color="#e3e3e0", lw=.6); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="upper left", fontsize=6.3, frameon=False, ncol=1)
fig.tight_layout(pad=0.4)
fig.savefig("paper/fig_map50_models.pdf"); fig.savefig("paper/fig_map50_models.png")
