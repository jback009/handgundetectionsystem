import os
from ultralytics import YOLO
import argparse

def train_model():
    parser = argparse.ArgumentParser(description='Train YOLO model on combined weapon dataset')
    parser.add_argument('--data', default='~/Sohas_weapon-Detection/combined_dataset/dataset.yaml', 
                       help='Path to dataset YAML file')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size for training')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--name', default='weapon_detector_combined', help='Training run name')
    
    args = parser.parse_args()
    
    # Expand user path
    data_path = os.path.expanduser(args.data)
    
    # Load a pretrained YOLO model
    model = YOLO('yolov8m.pt')  # Using medium model for good balance of speed/accuracy
    
    # Train the model
    results = model.train(
        data=data_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        patience=15,  # Stop training if no improvement for 15 epochs
        lr0=0.01,     # Initial learning rate
        lrf=0.01,     # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,      # box loss gain
        cls=0.5,      # cls loss gain
        dfl=1.5,      # dfl loss gain
        hsv_h=0.015,  # image HSV-Hue augmentation (fraction)
        hsv_s=0.7,    # image HSV-Saturation augmentation (fraction)
        hsv_v=0.4,    # image HSV-Value augmentation (fraction)
        degrees=0.0,  # image rotation (+/- deg)
        translate=0.1,  # image translation (+/- fraction)
        scale=0.5,    # image scale (+/- gain)
        shear=0.0,    # image shear (+/- deg)
        perspective=0.0,  # image perspective (+/- fraction), range 0-0.001
        flipud=0.0,   # image flip up-down (probability)
        fliplr=0.5,   # image flip left-right (probability)
        mosaic=1.0,   # image mosaic (probability)
        mixup=0.0,    # image mixup (probability)
        copy_paste=0.0,  # image copy paste (probability)
    )
    
    # Get the path where results are saved
    save_dir = results.save_dir if hasattr(results, 'save_dir') else model.trainer.save_dir
    
    print("Training completed!")
    print(f"Results saved to: {save_dir}")
    
    return model

if __name__ == "__main__":
    train_model()