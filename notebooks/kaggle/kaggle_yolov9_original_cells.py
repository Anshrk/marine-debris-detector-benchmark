# The cells used in the Kaggle notebook "marine-debris-yolov9" (kept for provenance).
# Cell 1: install + download   (the Roboflow key came from a Kaggle secret)
#   !pip install -q -U ultralytics roboflow
#   from kaggle_secrets import UserSecretsClient
#   from roboflow import Roboflow
#   key = UserSecretsClient().get_secret("ROBOFLOW_KEY")
#   dataset = Roboflow(api_key=key).workspace("mekhala-bz4an").project("underwater_marine-debris").version(1).download("yolov8")
# Cell 2: clean split + /kaggle/working/final.yaml   (same logic as kaggle_overnight.ipynb section 2)
# Cell 3: train and evaluate
from ultralytics import YOLO
MODEL = "yolov9m.pt"
name = MODEL.replace(".pt", "")
model = YOLO(MODEL)
model.train(data="/kaggle/working/final.yaml", epochs=110, patience=30, imgsz=640,
            batch=16, device=[0, 1], seed=0, mosaic=1.0, mixup=0.2, cache="ram",
            project="/kaggle/working/runs", name=f"{name}_final", plots=False)
best = YOLO(f"/kaggle/working/runs/{name}_final/weights/best.pt")
for split in ["val", "test"]:
    m = best.val(data="/kaggle/working/final.yaml", split=split, imgsz=640, batch=16, plots=False)
    print(f"RESULT {name} {split}: P={m.box.mp:.4f} R={m.box.mr:.4f} mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f}")
