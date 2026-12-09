Second-dataset runs (ICRA19) on YOUR OWN Kaggle account
=======================================================

File: kaggle_I_icra19.ipynb  (trains YOLOv8m, YOLOv9m and YOLO26m on Trash-ICRA19; about 7 hours of GPU in total (75 epochs per model))

Use only your own Kaggle account. No Roboflow key is needed for this one.

1. kaggle.com/code -> New Notebook -> File -> Import Notebook -> choose kaggle_I_icra19.ipynb
2. Add Input -> Datasets -> search "Trash-ICRA19-YOLO-Format" (owner: hasanmahmudshanto) -> add it.
3. Settings: Accelerator = GPU T4 x2, Internet = ON.
4. FIRST RUN (quick test, about 10 minutes): leave "SMOKE = True" at the top of the first cell.
   Save Version -> Save & Run All. When it finishes, open Logs and check for lines starting with
   "RESULT ICRA19". If you see "FAILED" or a Traceback, send the last 30 lines of the log to Ansh.
5. FULL RUN: change "SMOKE = True" to "SMOKE = False", then Save Version -> Save & Run All again.
   Do not cancel it once it is running. You can close the tab.
6. When it says Complete, download from the Output tab, folder "results":
      results_icra19.csv   and   per_class_icra19.csv
   Also copy the lines that start with "RESULT ICRA19" from the Logs tab.
   Send those to Ansh.

Important: do not change anything else in the notebook (epochs, split seed, batch size, image size).
Every model must use the same settings so the comparison is fair. Only the MODELS list may differ.

Quota note: check "Your Kaggle Quota" (GPU hours) before starting; the full run needs about 7 hours.
If you are short, remove "yolo26m.pt" from the MODELS list and send Ansh a note: he will run it.
