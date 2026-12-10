#!/usr/bin/env python3
"""Fig. SSIM: best SSIM of each cleaned test image against the 3589 training images (96 -> 64 px greyscale; results/all18/test_max_ssim.csv).
Writes paper/fig_ssim_hist.{pdf,png}."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pd.read_csv("results/all18/test_max_ssim.csv").max_ssim_to_train
fig, ax = plt.subplots(figsize=(3.45, 2.2), dpi=300)
ax.hist(d, bins=[i / 20 for i in range(0, 21)], color="#2a73d0", edgecolor="white", linewidth=.5)
for thr, col in ((0.90, "#e6a317"), (0.95, "#d6451b")):
    n = int((d >= thr).sum()); ax.axvline(thr, color=col, lw=1.1, ls="--")
    ax.text(thr - 0.01, ax.get_ylim()[1] * (0.93 if thr == 0.95 else 0.80), f"$\\geq${thr:.2f}: {n} images\n({100 * n / len(d):.1f}%)", ha="right", fontsize=6.2, color=col)
ax.set_xlabel("best SSIM against the training images", fontsize=7); ax.set_ylabel("test images", fontsize=7)
ax.tick_params(labelsize=6.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.4); fig.savefig("paper/fig_ssim_hist.pdf"); fig.savefig("paper/fig_ssim_hist.png")
print("n =", len(d), "| >=0.95:", int((d >= .95).sum()), "| >=0.90:", int((d >= .9).sum()))
