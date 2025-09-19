from ultralytics import YOLO
import os

# Load the pretrained model
model = YOLO('yolov8n.pt')

# Train with better parameters for imbalanced data
results = model.train(
    data='/home/jonathanbackues/weapon_detection/data.yaml',
    epochs=100,
    imgsz=640,
    batch=8,
    name='weapon_detector_v2',
    patience=20,  # More patience for imbalanced data
    save=True,
    exist_ok=True,
    # Add class weights to handle imbalance
    cos_lr=True,  # Cosine learning rate scheduler
    # Data augmentation
    hsv_h=0.015,  # HSV-Hue augmentation
    hsv_s=0.7,    # HSV-Saturation augmentation  
    hsv_v=0.4,    # HSV-Value augmentation
    translate=0.1,  # Image translation
    scale=0.5,    # Image scaling
    fliplr=0.5,   # Horizontal flip
    mosaic=1.0,   # Mosaic augmentation
)

print("Training completed!")
