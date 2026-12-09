Seed runs for my3
=================

Purpose: train every model with two more random seeds (seeds 1 and 2) under the SAME settings as seed 0,
so the paper can report mean and standard deviation. Everyone runs a different share; nothing overlaps.

Your notebooks (in this folder):
  - seeds_my3_1.ipynb: YOLOv9m seed 1, YOLOv9m seed 2, YOLOv8m seed 2 (about 6.9 h)
  - seeds_my3_2.ipynb: YOLO11m seed 1, YOLO11m seed 2, YOLO26m seed 2 (about 6.1 h)

GPU quota needed on YOUR Kaggle account: about 13.0 h. Check 'Your Kaggle Quota' first.
Calendar time if you start both notebooks at the same time: about 7 to 8 h (the two notebooks run at the same time), plus any queue wait.

STEPS (do these in your OWN Kaggle account; every person uses their own account and their own Roboflow key)
1. Roboflow key: roboflow.com -> Settings -> API Keys -> copy your Private API Key. Do not paste it anywhere else.
2. kaggle.com/code -> New Notebook -> File -> Import Notebook -> choose the first notebook above.
3. Add-ons -> Secrets -> Add Secret: label  ROBOFLOW_KEY , value = your key, toggle ON for this notebook.
4. Settings: Accelerator = GPU T4 x2, Internet = ON.
5. Save Version -> Save & Run All (Commit). You can close the tab. Do NOT cancel it once it is running.
   If you have two notebooks, import the second one the same way and start it too (Kaggle allows two GPU sessions at once).
6. Do not change anything inside the notebooks (epochs, batch size, seeds, model list). Same settings for everyone.

WHEN IT FINISHES (status Complete)
  - Output tab -> folder 'results': download results.csv and per_class.csv from each notebook.
  - Logs tab: copy the lines that start with 'RESULT'.
  - Send those to Ansh. If a notebook stops with an error, send the last 30 lines of its log.

NOTES
  - Only results from finished models are saved; if a notebook is cut off, the finished ones are still in results.csv.
  - The log only appears when the run has ended (Kaggle does not show it while it runs).
