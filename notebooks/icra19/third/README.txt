ICRA19 runs for the third person
==============================

Purpose: repeat the model comparison on a SECOND dataset (Trash-ICRA19) that is split by VIDEO, to see whether the
conclusions hold on different data. One seed, same recipe as the main dataset (75 epochs, patience 30).

Your notebooks (in this folder), start BOTH at the same time (Kaggle allows two GPU sessions at once):
  - icra19_yolov10m.ipynb  (2.3 h)
  - icra19_yolo26m.ipynb  (2.3 h)

GPU quota needed on YOUR Kaggle account: about 4.6 h in total. Calendar time: about 2.8 h (they run in parallel), plus queue wait.

SETUP FOR EACH NOTEBOOK (own Kaggle account only)
1. kaggle.com/code -> New Notebook -> File -> Import Notebook -> choose the notebook.
2. Add Input -> Datasets -> search "Trash-ICRA19-YOLO-Format" (owner: hasanmahmudshanto) -> add it. NOTHING ELSE as input.
3. Settings: Accelerator = GPU T4 x2, Internet = ON. No Roboflow key is needed for this one.
4. OPTIONAL QUICK TEST (about 10 minutes): the notebook now starts with SMOKE = False (full run). To test first, change it to "SMOKE = True" at the top, then Save Version -> Save & Run All.
   Check the Logs for lines starting with "RESULT ICRA19". If you see FAILED or a Traceback, send the last 30 lines to Ansh.
5. FULL RUN: make sure it says "SMOKE = False" (the default) and run (Save Version -> Save & Run All). Do not cancel it once it is running.
6. Do not change anything else (epochs, split seed, batch size, image size).

WHEN IT FINISHES
  - Output tab -> folder "results": download results_icra19.csv and per_class_icra19.csv.
  - Copy the lines that start with "RESULT ICRA19" from the Logs tab. Send everything to Ansh.
