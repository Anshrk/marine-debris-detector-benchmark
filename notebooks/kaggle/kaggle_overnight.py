# Kaggle overnight runner: equal-protocol training of several detectors on a clean split.
# Paste into ONE code cell of a fresh Kaggle notebook (GPU T4 x2, Internet ON,
# Secret "ROBOFLOW_KEY" attached), then Save Version -> Save & Run All.
#
# Outputs (Output tab):
#   results/results.csv        one row per (model, seed): val + test metrics, time, losses
#   results/per_class.csv      per-class AP50 for val and test
#   results/ssim_threshold.csv SSIM duplicate-filter precision/recall per threshold
#   runs/<model>_s<seed>_final/  weights + results.csv for each run
#
# Kaggle caps one commit run (possibly ~9 h): keep MODELS to 2 medium models per notebook.

# ----------------------------- CONFIG ---------------------------------------
MODELS = ["yolov10m.pt", "yolo26m.pt", "yolo11m.pt"]   # ~2.5 h each
# Other notebooks:  ["yolov8m.pt", "rtdetr-l.pt"]  or  ["yolov9m.pt"]
SEEDS = [0]                  # add 1, 2 in later notebooks for mean +- std
EPOCHS = 110
PATIENCE = 30
IMGSZ = 640
BATCH = 16
BATCH_OVERRIDE = {"rtdetr-l.pt": 8}   # heavier models that may run out of GPU memory at 16
TIME_BUDGET_H = 8.5          # unverified session cap (docs unclear, maybe 9 h): do not start a run that would not fit
DEFAULT_RUN_H = 3.0          # assumed length of a run before one has been timed
RUN_SSIM_EVAL = True
JOBS = None                  # optional exact list of (model, seed) pairs, e.g. [("yolov9m.pt", 1), ("yolov8m.pt", 2)]; overrides MODELS x SEEDS
EST_H = {"yolov8m.pt": 1.9, "yolov9m.pt": 2.6, "yolov10m.pt": 2.2, "yolo11m.pt": 2.0, "yolo26m.pt": 2.2, "rtdetr-l.pt": 5.0}   # expected hours on T4 x2
# ----------------------------------------------------------------------------

import os, re, sys, json, time, shutil, subprocess, traceback
T0 = time.time()
elapsed_h = lambda: (time.time() - T0) / 3600

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "roboflow"], check=True)

import yaml
import numpy as np
import pandas as pd

OUT = "/kaggle/working/results"
os.makedirs(OUT, exist_ok=True)

# ---- 1. dataset -------------------------------------------------------------
try:
    from kaggle_secrets import UserSecretsClient
    key = UserSecretsClient().get_secret("ROBOFLOW_KEY")
except Exception:
    key = os.environ.get("ROBOFLOW_KEY")
assert key, "Add a Kaggle secret named ROBOFLOW_KEY and attach it to this notebook"

from roboflow import Roboflow
rf = Roboflow(api_key=key)
ds = rf.workspace("mekhala-bz4an").project("underwater_marine-debris").version(1).download("yolov8")
root = ds.location
clean = "/kaggle/working/clean"
print("dataset at", root)

# ---- 2. clean split (drop valid/test images whose original also appears earlier) ----
stem = lambda n: re.split(r"\.rf\.", n)[0]
stems = {s: {stem(n) for n in os.listdir(f"{root}/{s}/images")} for s in ["train", "valid", "test"]}
for split, banned in [("valid", stems["train"]), ("test", stems["train"] | stems["valid"])]:
    os.makedirs(f"{clean}/{split}/images", exist_ok=True)
    os.makedirs(f"{clean}/{split}/labels", exist_ok=True)
    kept = total = 0
    for n in os.listdir(f"{root}/{split}/images"):
        total += 1
        if stem(n) in banned:
            continue
        shutil.copy(f"{root}/{split}/images/{n}", f"{clean}/{split}/images/{n}")
        lab = os.path.splitext(n)[0] + ".txt"
        shutil.copy(f"{root}/{split}/labels/{lab}", f"{clean}/{split}/labels/{lab}")
        kept += 1
    print(f"{split}: kept {kept} of {total}")

names = yaml.safe_load(open(f"{root}/data.yaml"))["names"]
DATA = "/kaggle/working/final.yaml"
yaml.dump({"path": "/kaggle/working", "train": f"{root}/train/images",
           "val": f"{clean}/valid/images", "test": f"{clean}/test/images", "names": names},
          open(DATA, "w"))

# ---- 3. train + evaluate every (seed, model) --------------------------------
from ultralytics import YOLO
import torch
DEVICES = list(range(torch.cuda.device_count())) or "cpu"   # works with 1 or 2 GPUs
print("GPUs:", DEVICES)

def loss_means(csv_path):
    # works for YOLO (box/cls/dfl) and RT-DETR (giou/cls/l1) logs: sum every train/* and val/* loss column
    d = pd.read_csv(csv_path)
    d.columns = [c.strip() for c in d.columns]
    num = lambda cols: sum(pd.to_numeric(d[c], errors="coerce") for c in cols) if cols else pd.Series([np.nan] * len(d))
    tr = num([c for c in d.columns if c.startswith("train/") and c.endswith("_loss")])
    va = num([c for c in d.columns if c.startswith("val/") and c.endswith("_loss")])
    clean = lambda s: float(s.replace([np.inf, -np.inf], np.nan).mean())
    return clean(tr), clean(va), len(d)

rows, per_class = [], []
durations = []
for seed in SEEDS:
    for model_name in MODELS:
        if JOBS and (model_name, seed) not in {tuple(j) for j in JOBS}: continue
        need = EST_H.get(model_name, DEFAULT_RUN_H)
        if elapsed_h() + need > TIME_BUDGET_H:
            print(f"SKIP {model_name} seed {seed}: {elapsed_h():.1f} h used, run needs ~{need:.1f} h")
            continue
        tag = f"{model_name.replace('.pt', '')}_s{seed}"
        print(f"\n######## {tag} (elapsed {elapsed_h():.2f} h) ########")
        t1 = time.time()
        try:
            model = YOLO(model_name)
            bs = BATCH_OVERRIDE.get(model_name, BATCH)
            model.train(data=DATA, epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=bs,
                        device=DEVICES, seed=seed, mosaic=1.0, mixup=0.2, cache="ram",
                        project="/kaggle/working/runs", name=f"{tag}_final", plots=False, exist_ok=True)
            train_min = (time.time() - t1) / 60
            run_dir = f"/kaggle/working/runs/{tag}_final"
            best = YOLO(f"{run_dir}/weights/best.pt")
            row = {"model": model_name.replace(".pt", ""), "seed": seed, "train_minutes": round(train_min, 1)}
            atl, avl, n_ep = loss_means(f"{run_dir}/results.csv")
            row.update({"epochs_run": n_ep, "ATL_sum": round(atl, 4), "AVL_sum": round(avl, 4)})
            for split in ["val", "test"]:
                m = best.val(data=DATA, split=split, imgsz=IMGSZ, batch=bs, plots=False, verbose=False)
                row.update({f"{split}_P": round(m.box.mp, 4), f"{split}_R": round(m.box.mr, 4),
                            f"{split}_mAP50": round(m.box.map50, 4), f"{split}_mAP50_95": round(m.box.map, 4)})
                row[f"{split}_infer_ms"] = round(m.speed["inference"], 1)
                for ci, ap in zip(m.box.ap_class_index, m.box.ap50):
                    per_class.append({"model": row["model"], "seed": seed, "split": split,
                                      "class": m.names[int(ci)], "AP50": round(float(ap), 4)})
                print(f"RESULT {tag} {split}: P={m.box.mp:.4f} R={m.box.mr:.4f} "
                      f"mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f}")
            rows.append(row)
            durations.append(train_min / 60)
        except Exception:
            print(f"FAILED {tag}:\n{traceback.format_exc()}")
        finally:
            # checkpoint after every run so a timeout never loses finished results
            pd.DataFrame(rows).to_csv(f"{OUT}/results.csv", index=False)
            pd.DataFrame(per_class).to_csv(f"{OUT}/per_class.csv", index=False)
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()

# ---- 4. SSIM duplicate-filter measurement (CPU) ------------------------------
def ssim_eval(n_each=100, size=96):
    import cv2, random
    from skimage.metrics import structural_similarity as ssim
    random.seed(0)
    load = lambda p: cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY), (size, size))
    train_dir = f"{root}/train/images"
    train_files = sorted(os.listdir(train_dir))
    refs = [load(f"{train_dir}/{f}") for f in train_files]

    def perturb(img_bgr):
        img = img_bgr.astype(np.float32) * random.uniform(0.9, 1.1)
        img += np.random.RandomState(random.randint(0, 9999)).normal(0, 4, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)

    dup_q, new_q = [], []
    for f in random.sample(train_files, n_each):
        im = perturb(cv2.imread(f"{train_dir}/{f}"))
        dup_q.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (size, size)))
    test_dir = f"{clean}/test/images"
    for f in random.sample(sorted(os.listdir(test_dir)), n_each):
        new_q.append(load(f"{test_dir}/{f}"))

    best_scores = lambda q: np.array([max(ssim(q_i, r) for r in refs) for q_i in q])
    s_dup, s_new = best_scores(dup_q), best_scores(new_q)
    out = []
    for th in np.arange(0.50, 1.00, 0.05):
        tp = int((s_dup >= th).sum()); fn = n_each - tp
        fp = int((s_new >= th).sum())
        out.append({"threshold": round(float(th), 2),
                    "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                    "recall": round(tp / (tp + fn), 3)})
    pd.DataFrame(out).to_csv(f"{OUT}/ssim_threshold.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))
    print("mean max-SSIM  duplicates:", s_dup.mean().round(3), " new:", s_new.mean().round(3))

if RUN_SSIM_EVAL and elapsed_h() < TIME_BUDGET_H + 0.5:
    try:
        ssim_eval()
    except Exception:
        print("SSIM eval failed:\n", traceback.format_exc())

# ---- 5. summary ---------------------------------------------------------------
print("\n================ SUMMARY ================")
if rows:
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if df["seed"].nunique() > 1:
        print(df.groupby("model")[["val_mAP50", "test_mAP50", "test_P", "test_R"]].agg(["mean", "std"]).round(4))
print(f"total elapsed: {elapsed_h():.2f} h")
