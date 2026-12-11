# Marine debris detection paper: project map

```
paper/            (local only, not in the repository) the manuscript
reference/        original material: teacher's two .docx reports, the first YOLO11 Kaggle notebook, original download zip
notebooks/
  kaggle/         notebooks and scripts to paste/import into Kaggle (see table below)
  for_friend/     the notebook + README for your friend's own Kaggle account
lab/              the same experiments as a command-line script for the college A100 (not used yet)
results/
  all_models_clean_split.csv   THE comparison table: every model, clean validation + test numbers
  yolov8m_summary/             results.csv, per_class.csv, ssim_threshold.csv from the YOLOv8m/RT-DETR run
  yolov10_yolo11_summary/      same for the YOLOv10m + YOLO11m run
  kaggle_logs/                 downloaded Kaggle logs (they only keep the last part of long runs)
models/           trained weights (best.pt) and per-epoch results.csv: yolov8m, rtdetr-l, yolo26m
                  all_best_weights/ = every best.pt in one place, LOCAL ONLY (git-ignored, not on GitHub; checksums in its README)
```

## Notebooks (notebooks/kaggle/)
| File | Purpose | Status |
|---|---|---|
| kaggle_overnight.ipynb / .py | train + evaluate several YOLO-family models, SSIM filter test | used (A run: yolov10m, yolo11m) |
| kaggle_B_yolov8_rtdetr.ipynb | YOLOv8m + RT-DETR-l | used (RT-DETR eval crashed, since fixed) |
| kaggle_E_yolo26_rtdetr.ipynb | YOLO26m + RT-DETR-l | not needed any more (weights recovered) |
| kaggle_F_eval_weights.ipynb | evaluate saved .pt files on the clean val/test splits | used (RT-DETR, YOLO26) |
| kaggle_G_audit_cpu.ipynb | CPU-only near-duplicate leakage audit (SSIM) | **used** (results in results/leakage_audit/); now saves all per-image scores |
| kaggle_H_ci_cost_robustness.ipynb | bootstrap confidence intervals, cost (params/FLOPs/latency), robustness to degradations, and scores on the strict no-near-duplicate test subset | written, NOT run yet (needs all six .pt files in one Kaggle dataset) |
| kaggle_I_icra19.ipynb (generic) and `notebooks/icra19/<person>/` (one notebook per model, 2 per person) | second dataset: Trash-ICRA19 re-split BY VIDEO (the shipped split leaks), trains the chosen models | written, untested (run SMOKE first; needs the Kaggle dataset `hasanmahmudshanto/trash-icra19-yolo-format` as an input) |
| kaggle_C_fasterrcnn.ipynb | torchvision Faster R-CNN, run with SMOKE_TEST first | done: test mAP50 81.5 (own eval), results in results/fasterrcnn/ |
| kaggle_D_florence2.ipynb | Florence-2 fine-tune, run with SMOKE_TEST first | written, untested |

## Where things stand (2026-12-09)
- Six models trained and tested on the same clean split, one seed each. Clean test mAP50: RT-DETR-l 94.1, YOLOv9m 93.0, YOLO26m 92.8, YOLOv8m 92.6, YOLO11m 91.9, YOLOv10m 91.7 (no clear winner).
- The paper text WAS rewritten on 2026-12-09 with the fair six-model results (no clear winner); red [Pending: ...] markers show what is still to add.
- Audit done: ~14% of cleaned test images still have an SSIM>=0.95 near-duplicate in train. Faster R-CNN done (in paper). To do: ICRA19 second dataset with a video-level split, Florence-2, seeds 1-2, paper rewrite, reference check, author biographies.


- results/all18/ (J: evaluation of all 18 models, summary via scripts/summarize_all18.py), results/icra19/ (second dataset)

## Licence
GNU Affero General Public License v3.0 (see LICENSE). The code calls Ultralytics, which is also AGPL-3.0. The datasets (Underwater Marine Debris on Roboflow, Trash-ICRA19) are not included and keep their own licences.
