How to run the training notebook on your own Kaggle account
===========================================================

File: kaggle_B_yolov8_rtdetr.ipynb   (trains YOLOv8m and RT-DETR-l, ~5-7 hours total)

Use YOUR OWN Kaggle account and YOUR OWN Roboflow key.

1. Roboflow key
   - roboflow.com -> sign in (free account) -> Settings -> API Keys -> copy the Private API Key.
   - Do not paste it into the notebook or send it to anyone.

2. New notebook on Kaggle
   - kaggle.com/code -> New Notebook.
   - File -> Import Notebook -> choose kaggle_B_yolov8_rtdetr.ipynb.

3. Secret
   - Add-ons -> Secrets -> Add Secret.
   - Label: ROBOFLOW_KEY   Value: your key.   Make sure the toggle for this notebook is ON.

4. Settings (Settings menu in the editor)
   - Accelerator: GPU T4 x2
   - Internet: ON

5. Run in the background
   - Click Save Version -> Save & Run All (Commit) -> Save.
   - You can close the tab. It may wait in the queue before starting.
   - Do NOT cancel it once it is running (partial output may be lost).

6. Check it
   - Notebook page -> Versions shows Queued / Running / Complete.
   - Logs and Output only appear when the run has finished.

7. When it says Complete
   - Output tab -> download the folder "results" (results.csv, per_class.csv, ssim_threshold.csv)
     and runs/<model>_s0_final/results.csv for each model.
   - Send those files, plus the log text lines starting with "RESULT", to Ansh.
   - Check that results.csv has one row for yolov8m and one for rtdetr-l.
     If a model shows FAILED in the log, tell Ansh the error text.

Do not change any settings at the top of the first cell (epochs, batch, seed, etc.).
All models must use the same settings so the comparison is fair.
