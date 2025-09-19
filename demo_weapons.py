from ultralytics import YOLO
import os

# Load the 6-class weapon model
model = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/weapon_detector_6class/weights/best.pt')

# Test on some images from the weapon dataset
test_images = [
    "/home/jonathanbackues/weapon_detection/val/images/Handgun_81.jpeg",
    "/home/jonathanbackues/weapon_detection/val/images/Grenade Launcher_62.jpeg"
]

for img_path in test_images:
    if os.path.exists(img_path):
        print(f"Testing: {img_path}")
        results = model(img_path)
        
        # Show results
        for result in results:
            if result.boxes is not None:
                print(f"Detected {len(result.boxes)} objects:")
                for box in result.boxes:
                    cls = int(box.cls[0].item())
                    conf = box.conf[0].item()
                    cls_name = model.names[cls]
                    print(f"  {cls_name}: {conf:.2f} confidence")
            
            # Save result
            result.save(filename=f"weapon_demo_{os.path.basename(img_path)}")
        print("---")
    else:
        print(f"Image not found: {img_path}")
