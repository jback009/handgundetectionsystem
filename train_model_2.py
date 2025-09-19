from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov8n.pt')

# Train on the handgun/knife dataset
results = model.train(
    data='/home/jonathanbackues/handgun_knife_dataset/handgun_knife_dataset/data.yaml',
    epochs=50,
    imgsz=640,
    batch=8,
    name='handgun_knife_detector',
    patience=10,
    save=True,
    exist_ok=True
)

print("Second model training completed!")
