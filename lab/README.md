# Running the experiments on the college A100

Everything here runs from a terminal. No Kaggle needed. Use the machine with the permission of whoever manages it.

## 0. What you need
- a Linux machine (or cluster node) with the A100 and CUDA drivers (`nvidia-smi` should show it)
- Python 3.10+ and internet access (to download the dataset and the model weights once)
- your own **Roboflow private API key** (roboflow.com -> Settings -> API Keys). Keep it out of files; pass it as an environment variable.

## 1. Setup (once)
```bash
python3 -m venv ~/marine-env && source ~/marine-env/bin/activate
pip install -r requirements.txt          # pins ultralytics==8.4.230, the version used for the Kaggle runs
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must say True and A100
```
If PyTorch is not installed with CUDA, install it first from pytorch.org, then run `pip install -r requirements.txt`.

## 2. Quick test (about 10 minutes) - do this first
```bash
export ROBOFLOW_KEY=your_key_here
python run_experiments.py --work ./work_smoke --models yolov8m --seeds 0 --epochs 2
```
It should print `valid: kept 961 of 1025` and `test: kept 473 of 513`, train 2 epochs, and print `RESULT ...` lines.
If the GPU memory is shared or small, add `--cache False`.

## 3. Near-duplicate leakage audit (CPU, about 10 min)
```bash
python run_experiments.py --work ./work --audit --skip-train
```
Writes `work/results/leakage_audit.csv`: how many held-out images have a near-identical training image (SSIM >= 0.90 / 0.95).

## 4. The full runs (leave running for hours)
```bash
tmux new -s marine          # or use nohup; this keeps it running if your connection drops
export ROBOFLOW_KEY=your_key_here
python run_experiments.py --work ./work --models yolov8m yolov9m yolov10m yolo11m yolo26m rtdetr-l --seeds 0 1 2 2>&1 | tee run.log
# detach with Ctrl-b then d ; come back with: tmux attach -t marine
```
- **Resumable.** If it stops, run the same command again: finished (model, seed) runs are skipped.
- Same protocol as the Kaggle runs: 110 epochs, patience 30, image size 640, batch 16, mosaic 1.0, mixup 0.2, seeds 0/1/2.
  (RT-DETR now also uses batch 16; on Kaggle it had to use 8.)
- Expect each run to be several times faster than on Kaggle's T4s. I have not measured it on an A100, so check the first run's time.

## 5. What to send back
Everything in `work/results/` (results.csv, per_class.csv, leakage_audit.csv, ssim_threshold.csv) and `run.log`.
Trained weights are in `work/runs/<model>_s<seed>_final/weights/best.pt` if needed.

## Notes
- Do not share your Roboflow key or put it in any file that is copied around.
- `--data-dir PATH` uses an already-downloaded Roboflow YOLOv8 export, if the machine has no internet.
- Optional: `--ssim` measures the SSIM duplicate filter (CPU, slow, already measured once).
