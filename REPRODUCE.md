# How to regenerate every result (if the Kaggle notebooks are lost)

Code, notebooks, results and the paper are in this repository. The trained weights (`models/all_best_weights/`, about 460 MB) are NOT in git (removed from the history on purpose); they are kept locally, in the Kaggle dataset `marine-weights-all`, and in a backup folder outside the repo. Keep one more copy on Drive or a disk.

## Data
Roboflow project `mekhala-bz4an/underwater_marine-debris`, version 1 (needs your own Roboflow key).
The clean split is rebuilt by the notebooks themselves (drop valid/test images whose Roboflow original name also occurs earlier).
Expected: 961 validation and 473 test images. Library: `ultralytics==8.4.230` (`lab/requirements.txt`).

## Which notebook gives which result
| Result | Notebook / script | Needs |
|---|---|---|
| Training of YOLOv8/9/10/11/26, RT-DETR (clean split, seed 0) | `notebooks/kaggle/kaggle_overnight.ipynb` (set `MODELS`), or `lab/run_experiments.py` | Roboflow key, GPU |
| YOLOv9m run (first version) | the first YOLOv9 notebook used simple cells, now in `notebooks/kaggle/kaggle_yolov9_original_cells.py`; same protocol as `kaggle_overnight` with `MODELS=["yolov9m.pt"]` | Roboflow key, GPU |
| Test scores for saved weights (RT-DETR, YOLO26) | `kaggle_F_eval_weights.ipynb` | the six `.pt` files as a Kaggle dataset |
| Confidence intervals, cost, robustness, strict no-near-duplicate subset | `kaggle_H_ci_cost_robustness.ipynb` (SMOKE=False) | the six `.pt` files as a Kaggle dataset |
| SSIM near-duplicate audit | `kaggle_G_audit_cpu.ipynb` (CPU only) | Roboflow key |
| SSIM duplicate-filter measurement | last stage of `kaggle_overnight` or `lab/run_experiments.py --ssim` | |
| Faster R-CNN baseline | `kaggle_C_fasterrcnn.ipynb` (SMOKE_TEST=False) | Roboflow key, GPU |
| Florence-2 baseline | `kaggle_D_florence2.ipynb` | Roboflow key, GPU |
| ICRA19 second dataset (video-level split) | `kaggle_I_icra19.ipynb` | Kaggle dataset `hasanmahmudshanto/trash-icra19-yolo-format` |

## What is stored here already
- Every headline number: `results/all_models_clean_split.csv`
- Per-model summaries: `results/yolov8m_summary/`, `results/yolov10_yolo11_summary/`
- Audit: `results/leakage_audit/`; confidence intervals, cost, robustness, strict subset: `results/ci_cost_robustness/`
- Per-epoch curves: `models/yolov8m`, `models/rtdetr-l`, `models/yolo26m`, `models/yolo11m_first_run`
- Raw Kaggle logs: `results/kaggle_logs/` (local only, git ignores them)

## Known gaps (small files that only exist on Kaggle until downloaded)
- `pairwise_diff.csv` and `test_max_ssim.csv` from notebook H's Output tab
- per-class results for RT-DETR and YOLO26 (`per_class_eval.csv` of the evaluation notebook)
- per-epoch `results.csv` for YOLOv9m, YOLOv10m and YOLO11m (the re-run)
All of these can be regenerated from the weights by re-running F and H.
