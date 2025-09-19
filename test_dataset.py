from ultralytics import YOLO
import os

# Check if we can load the dataset config
dataset_path = '/home/jonathanbackues/weapon_detection/data.yaml'

if os.path.exists(dataset_path):
    print("Dataset config found!")
    
    # Test loading a pretrained model
    model = YOLO('yolov8n.pt')
    print("Model loaded successfully!")
    
    # Test if we can see the training images
    train_path = '/home/jonathanbackues/weapon_detection/train/images'
    if os.path.exists(train_path):
        images = os.listdir(train_path)
        print(f"Found {len(images)} training images")
        if images:
            print(f"First image: {images[0]}")
    else:
        print("Train path not found")
else:
    print("Dataset config not found")
