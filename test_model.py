from ultralytics import YOLO
import cv2
import os

# Load the best model
model = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/weapon_detector/weights/best.pt')

# Test on a few validation images
val_images_path = '/home/jonathanbackues/weapon_detection/val/images'
test_images = [os.path.join(val_images_path, f) for f in os.listdir(val_images_path)][:3]

for image_path in test_images:
    if os.path.exists(image_path):
        print(f"Testing: {image_path}")
        # Run inference
        results = model(image_path)
        
        # Display results
        for result in results:
            if result.boxes is not None:
                print(f"Detected {len(result.boxes)} objects")
                for box in result.boxes:
                    cls = int(box.cls[0].item())
                    conf = box.conf[0].item()
                    print(f"  Class {cls}: {conf:.2f} confidence")
            
            # Save the result
            result.save(filename=f"result_{os.path.basename(image_path)}")
        
        print("---")
