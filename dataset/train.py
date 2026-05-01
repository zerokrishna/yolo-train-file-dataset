from ultralytics import YOLO

# ----------------------------
# Load segmentation model
# ----------------------------
model = YOLO("yolo11n-seg.pt")   # or yolo11s-seg.pt for better accuracy

# ----------------------------
# Train the model
# ----------------------------
results = model.train(
    task="segment",
    data="data.yaml",      # path to your data.yaml
    epochs=50,
    imgsz=640,
    batch=16,
    device='cpu',              # use GPU (0). Use "cpu" if no GPU
    workers=8,
    patience=50,           # early stopping
    project="runs/segment",
    name="custom_seg"
)

print("Training completed!")
