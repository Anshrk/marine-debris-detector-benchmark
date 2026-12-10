#!/usr/bin/env python3
"""Fig. 1 (workflow diagram) -> paper/fig_workflow.pdf / .png (replaces the old black-circle placeholder)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

steps = [
    ("1  Data", "Roboflow marine-debris dataset\n15 classes, 5,127 images", "#dbe9f6"),
    ("2  Clean split", "remove shared source images\nvalid 961 / test 473\nSSIM near-duplicate audit", "#dbe9f6"),
    ("3  Train", "six detectors + Faster R-CNN\nsame protocol, COCO-pretrained", "#e3f2dc"),
    ("4  Evaluate", "mAP50, bootstrap CIs, cost,\nnoise / blur / haze robustness", "#e3f2dc"),
    ("5  Filter", "SSIM filter rejects images\nalready in the training set", "#fbe9d4"),
]
fig, ax = plt.subplots(figsize=(3.45, 3.6), dpi=300)
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
h, gap = 1.5, 0.45
y = 10 - h
for i, (t, d, c) in enumerate(steps):
    ax.add_patch(FancyBboxPatch((0.3, y), 9.4, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=c, ec="#33414f", lw=0.8))
    ax.text(0.7, y + h * 0.72, t, fontsize=7.5, fontweight="bold", va="center", color="#1b2733", family="DejaVu Sans")
    ax.text(0.7, y + h * 0.33, d, fontsize=6.2, va="center", color="#1b2733", family="DejaVu Sans", linespacing=1.15)
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch((5, y), (5, y - gap), arrowstyle="-|>", mutation_scale=7, color="#33414f", lw=0.9))
    y -= h + gap
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig("paper/fig_workflow.pdf"); fig.savefig("paper/fig_workflow.png")
