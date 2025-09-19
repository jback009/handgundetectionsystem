from ultralytics import YOLO

model = YOLO('yolov8n.pt')

results = model.train(
    data='/home/jonathanbackues/weapon_detection/data.yaml',
    epochs=80,
    imgsz=640,
    batch=8,
    name='weapon_detector_fixed',
    patience=15,
    save=True,
    exist_ok=True,
    # Strong augmentation to help with limited data
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    translate=0.2,
    scale=0.9,
    fliplr=0.5,
    mosaic=1.0,
)

print("Training completed with corrected classes!")
