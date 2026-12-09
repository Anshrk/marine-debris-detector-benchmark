# ICRA19 (second dataset): who runs what

One notebook per model (6), two per person. One seed. 75 epochs, patience 30, ultralytics 8.4.230.
Needs: the Kaggle dataset `Trash-ICRA19-YOLO-Format` (hasanmahmudshanto) as the ONLY input, GPU T4 x2, Internet on. No Roboflow key.

| Person | Notebooks | GPU hours (est.) | Calendar time (2 at once) |
|---|---|---|---|
| ansh | rtdetr-l, yolov8m | 7.2 | about 5.7 h |
| shah | yolov9m, yolo11m | 4.8 | about 3.2 h |
| my3 | yolov10m, yolo26m | 4.6 | about 2.8 h |

Times are estimates scaled from the main-dataset runs (75 epochs on about 5,400 training frames).
Do these AFTER the seed runs for people who already carry a big seed share (shah, the third person), or on the same day if quota allows.
Superseded: the earlier three-model package in `notebooks/for_friend/kaggle_I_icra19.ipynb`.
