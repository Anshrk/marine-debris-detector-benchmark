#!/usr/bin/env python3
"""Equal-protocol training + evaluation of several detectors on the clean Underwater Marine Debris split.

Runs on any machine with a CUDA GPU (written for a single A100). Resumable: finished (model, seed)
runs are skipped, so you can stop it and start it again. Results are written after every run.

Example (see README.md):
    export ROBOFLOW_KEY=xxxx            # your own Roboflow private API key
    python run_experiments.py --models yolov8m yolov9m yolov10m yolo11m yolo26m rtdetr-l --seeds 0 1 2

Outputs in <work>/results/ :  results.csv, per_class.csv, ssim_threshold.csv, leakage_audit.csv
Run folders (weights, per-epoch csv) in <work>/runs/<model>_s<seed>_final/
"""
import argparse, os, re, sys, json, time, shutil, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="./work", help="working folder (dataset, runs, results)")
ap.add_argument("--models", nargs="+", default=["yolov8m", "yolov9m", "yolov10m", "yolo11m", "yolo26m", "rtdetr-l"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--epochs", type=int, default=110)
ap.add_argument("--patience", type=int, default=30)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16, help="total batch size; keep 16 so every model uses the same protocol")
ap.add_argument("--device", default="0", help="CUDA device id(s), e.g. 0 or 0,1")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--cache", default="ram", help="ram | disk | False")
ap.add_argument("--data-dir", default=None, help="existing Roboflow YOLOv8 export (train/valid/test + data.yaml) instead of downloading")
ap.add_argument("--audit", action="store_true", help="measure near-duplicate leakage between splits with SSIM (CPU, ~10 min)")
ap.add_argument("--ssim", action="store_true", help="measure the SSIM duplicate filter (CPU, can take an hour)")
ap.add_argument("--skip-train", action="store_true", help="only prepare data / audits")
args = ap.parse_args()

import numpy as np, pandas as pd, yaml
WORK = os.path.abspath(args.work); OUT = f"{WORK}/results"; RUNS = f"{WORK}/runs"; CLEAN = f"{WORK}/clean"
os.makedirs(OUT, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
T0 = time.time(); hrs = lambda: (time.time() - T0) / 3600

# ---- 1. dataset ---------------------------------------------------------------------------
if args.data_dir:
    root = os.path.abspath(args.data_dir)
else:
    key = os.environ.get("ROBOFLOW_KEY"); assert key, "set ROBOFLOW_KEY (your own Roboflow key) or pass --data-dir"
    from roboflow import Roboflow
    cwd = os.getcwd(); os.chdir(WORK)
    root = os.path.abspath(Roboflow(api_key=key).workspace("mekhala-bz4an").project("underwater_marine-debris")
                           .version(1).download("yolov8").location)
    os.chdir(cwd)
print("dataset:", root)

# ---- 2. clean split (drop valid/test images whose Roboflow original also appears earlier) -----
stem = lambda n: re.split(r"\.rf\.", n)[0]
stems = {s: {stem(n) for n in os.listdir(f"{root}/{s}/images")} for s in ["train", "valid", "test"]}
for split, banned in [("valid", stems["train"]), ("test", stems["train"] | stems["valid"])]:
    shutil.rmtree(f"{CLEAN}/{split}", ignore_errors=True)
    os.makedirs(f"{CLEAN}/{split}/images"); os.makedirs(f"{CLEAN}/{split}/labels")
    kept = total = 0
    for n in os.listdir(f"{root}/{split}/images"):
        total += 1
        if stem(n) in banned: continue
        os.symlink(os.path.abspath(f"{root}/{split}/images/{n}"), f"{CLEAN}/{split}/images/{n}")
        lab = os.path.splitext(n)[0] + ".txt"
        shutil.copy(f"{root}/{split}/labels/{lab}", f"{CLEAN}/{split}/labels/{lab}"); kept += 1
    print(f"{split}: kept {kept} of {total}   (expected 961/1025 valid, 473/513 test)")
names = yaml.safe_load(open(f"{root}/data.yaml"))["names"]
DATA = f"{WORK}/final.yaml"
yaml.dump({"path": WORK, "train": f"{root}/train/images", "val": f"{CLEAN}/valid/images",
           "test": f"{CLEAN}/test/images", "names": names}, open(DATA, "w"))

# ---- 3. optional CPU audits ------------------------------------------------------------------
def load_gray(p, size):
    import cv2
    return cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY), (size, size))

def leakage_audit(size=64):
    """Near-duplicate leakage: for every held-out image, the highest SSIM against any TRAIN image."""
    from skimage.metrics import structural_similarity as ssim
    tr = [load_gray(f"{root}/train/images/{f}", size) for f in sorted(os.listdir(f"{root}/train/images"))]
    rows = []
    for name, d in [("valid (clean)", f"{CLEAN}/valid/images"), ("test (clean)", f"{CLEAN}/test/images"),
                    ("test (original)", f"{root}/test/images")]:
        best = np.array([max(ssim(load_gray(f"{d}/{f}", size), t) for t in tr) for f in sorted(os.listdir(d))])
        rows.append({"split": name, "n": len(best), "median_max_ssim": round(float(np.median(best)), 3),
                     "frac_ge_0.90": round(float((best >= 0.90).mean()), 3), "frac_ge_0.95": round(float((best >= 0.95).mean()), 3)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/leakage_audit.csv", index=False)

def ssim_filter_eval(n_each=100, size=96):
    import cv2, random
    from skimage.metrics import structural_similarity as ssim
    random.seed(0); np.random.seed(0)
    files = sorted(os.listdir(f"{root}/train/images")); refs = [load_gray(f"{root}/train/images/{f}", size) for f in files]
    def perturb(im):
        im = im.astype(np.float32) * random.uniform(0.9, 1.1) + np.random.normal(0, 4, im.shape)
        _, enc = cv2.imencode(".jpg", np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 60])
        return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    dup = [cv2.resize(perturb(cv2.imread(f"{root}/train/images/{f}")), (size, size)) for f in random.sample(files, n_each)]
    tf = sorted(os.listdir(f"{CLEAN}/test/images")); new = [load_gray(f"{CLEAN}/test/images/{f}", size) for f in random.sample(tf, n_each)]
    sc = lambda q: np.array([max(ssim(x, r) for r in refs) for x in q])
    sd, sn = sc(dup), sc(new); out = []
    for th in np.arange(0.50, 1.0, 0.05):
        tp = int((sd >= th).sum()); fp = int((sn >= th).sum())
        out.append({"threshold": round(float(th), 2), "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / n_each, 3)})
    pd.DataFrame(out).to_csv(f"{OUT}/ssim_threshold.csv", index=False); print(pd.DataFrame(out).to_string(index=False))

if args.audit: leakage_audit()
if args.ssim: ssim_filter_eval()
if args.skip_train: sys.exit(0)

# ---- 4. train + evaluate -----------------------------------------------------------------------
from ultralytics import YOLO
import torch
print("ultralytics", __import__("ultralytics").__version__, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")

def loss_means(csv):
    d = pd.read_csv(csv); d.columns = [c.strip() for c in d.columns]
    s = lambda pre: sum(pd.to_numeric(d[c], errors="coerce") for c in d.columns if c.startswith(pre) and c.endswith("_loss"))
    f = lambda x: float(x.replace([np.inf, -np.inf], np.nan).mean())
    return f(s("train/")), f(s("val/")), len(d)

rcsv, pcsv = f"{OUT}/results.csv", f"{OUT}/per_class.csv"
rows = pd.read_csv(rcsv).to_dict("records") if os.path.exists(rcsv) else []
pcls = pd.read_csv(pcsv).to_dict("records") if os.path.exists(pcsv) else []
done = {(r["model"], int(r["seed"])) for r in rows}
bsz = args.batch; cache = False if args.cache == "False" else args.cache
for seed in args.seeds:
    for model_name in args.models:
        short = model_name.replace(".pt", "")
        if (short, seed) in done: print(f"skip {short} seed {seed}: already in results.csv"); continue
        tag = f"{short}_s{seed}"; run_dir = f"{RUNS}/{tag}_final"
        print(f"\n######## {tag}  (elapsed {hrs():.2f} h) ########", flush=True); t1 = time.time()
        try:
            YOLO(f"{short}.pt").train(data=DATA, epochs=args.epochs, patience=args.patience, imgsz=args.imgsz, batch=bsz,
                                      device=args.device, workers=args.workers, seed=seed, mosaic=1.0, mixup=0.2, cache=cache,
                                      project=RUNS, name=f"{tag}_final", plots=False, exist_ok=True)
            tmin = (time.time() - t1) / 60; best = YOLO(f"{run_dir}/weights/best.pt")
            atl, avl, nep = loss_means(f"{run_dir}/results.csv")
            row = {"model": short, "seed": seed, "train_minutes": round(tmin, 1), "epochs_run": nep, "ATL_sum": round(atl, 4), "AVL_sum": round(avl, 4)}
            for split in ["val", "test"]:
                m = best.val(data=DATA, split=split, imgsz=args.imgsz, batch=bsz, device=args.device, plots=False, verbose=False)
                row.update({f"{split}_P": round(m.box.mp, 4), f"{split}_R": round(m.box.mr, 4), f"{split}_mAP50": round(m.box.map50, 4),
                            f"{split}_mAP50_95": round(m.box.map, 4), f"{split}_infer_ms": round(m.speed["inference"], 1)})
                for ci, ap in zip(m.box.ap_class_index, m.box.ap50):
                    pcls.append({"model": short, "seed": seed, "split": split, "class": m.names[int(ci)], "AP50": round(float(ap), 4)})
                print(f"RESULT {tag} {split}: P={m.box.mp:.4f} R={m.box.mr:.4f} mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f}", flush=True)
            rows.append(row)
        except Exception:
            print(f"FAILED {tag}:\n{traceback.format_exc()}", flush=True)
        finally:
            pd.DataFrame(rows).to_csv(rcsv, index=False); pd.DataFrame(pcls).to_csv(pcsv, index=False)
            import gc; gc.collect(); torch.cuda.empty_cache()

print("\n================ SUMMARY ================")
if rows:
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    if df["seed"].nunique() > 1:
        print(df.groupby("model")[["val_mAP50", "test_mAP50", "test_P", "test_R"]].agg(["mean", "std"]).round(4))
print(f"total elapsed: {hrs():.2f} h")
