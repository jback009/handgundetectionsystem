from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov8n.pt')

# Train on the first dataset (6 weapons)
results = model.train(
    data='/home/jonathanbackues/weapon_detection/data.yaml',
    epochs=50,
    imgsz=640,
    batch=8,
    name='weapon_detector_6class',
    patience=10,
    save=True,
    exist_ok=True
)

print("First model training completed!")
