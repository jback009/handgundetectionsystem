from ultralytics import YOLO
import os

# Load a pretrained YOLOv8n model
model = YOLO('yolov8n.pt')

# Train the model
results = model.train(
    data='/home/jonathanbackues/weapon_detection/data.yaml',
    epochs=50,
    imgsz=640,
    batch=8,
    name='weapon_detector',
    patience=10,  # Stop training if no improvement for 10 epochs
    save=True,
    exist_ok=True
)

print("Training completed!")
