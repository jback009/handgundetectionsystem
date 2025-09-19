from ultralytics import YOLO
import cv2
import os

# Load the handgun/knife model
model = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/handgun_knife_detector/weights/best.pt')

# Get actual image paths from the dataset
val_path = '/home/jonathanbackues/handgun_knife_dataset/handgun_knife_dataset/images/val'
test_images = []

if os.path.exists(val_path):
    images = os.listdir(val_path)
    if images:
        test_images = [os.path.join(val_path, img) for img in images[:2]]  # First 2 images

# Also test with the weapon detection image
test_images.append("/home/jonathanbackues/weapon_detection/val/images/Handgun_81.jpeg")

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
            result.save(filename=f"demo_{os.path.basename(img_path)}")
        print("---")
    else:
        print(f"Image not found: {img_path}")
