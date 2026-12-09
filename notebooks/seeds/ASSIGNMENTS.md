# Seed runs: who runs what

Goal: seeds 1 and 2 for all six models (seed 0 is done). 12 runs in total, about 31 GPU hours.
Same settings as seed 0 (110 epochs, patience 30, batch 16, RT-DETR batch 8, mosaic 1.0, mixup 0.2, ultralytics 8.4.230).

| Person | Notebook | Runs | Est. time (T4 x2) |
|---|---|---|---|
| ansh | `ansh/seeds_ansh_1.ipynb` | RT-DETR-l seed 1 | 5.0 h |
| namrata | `namrata/seeds_namrata_1.ipynb` | RT-DETR-l seed 2, YOLOv8m seed 1 | 6.8 h |
| namrata | `namrata/seeds_namrata_2.ipynb` | YOLOv10m seeds 1 and 2, YOLO26m seed 1 | 6.5 h |
| my3 | `my3/seeds_my3_1.ipynb` | YOLOv9m seeds 1 and 2, YOLOv8m seed 2 | 6.9 h |
| my3 | `my3/seeds_my3_2.ipynb` | YOLO11m seeds 1 and 2, YOLO26m seed 2 | 6.1 h |

GPU quota per person: ansh 5.0 h, namrata 13.3 h, my3 13.0 h. Calendar time: about 7 to 8 h (namrata, my3 run two notebooks at once), plus queueing.
Ansh has the lightest share because his weekly quota is mostly used.

Every (model, seed) pair for seeds 1 and 2 appears exactly once (checked by script).
Results come back as results.csv and per_class.csv from each notebook; they are merged into `results/` and the paper's tables.
