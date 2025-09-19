import cv2
import numpy as np
from ultralytics import YOLO
import os

class StreamGuard:
    def __init__(self):
        # Load both models
        self.model_weapons = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/weapon_detector_6class/weights/best.pt')
        self.model_handgun_knife = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/handgun_knife_detector/weights/best.pt')
        
        # Class names for both models
        self.weapon_classes = ['Automatic Rifle', 'Bazooka', 'Grenade Launcher', 'SMG', 'Sniper', 'Sword']
        self.handgun_knife_classes = ['Knife', 'Handgun']
        
        print("Both models loaded successfully!")
    
    def process_frame(self, frame, confidence_threshold=0.5):
        """Process a single frame with both models"""
        # Run both models
        results_weapons = self.model_weapons(frame)
        results_hk = self.model_handgun_knife(frame)
        
        # Process results from first model (6 weapons)
        for result in results_weapons:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    
                    if conf > confidence_threshold and cls < len(self.weapon_classes):
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        # Apply blur to the detected region
                        roi = frame[y1:y2, x1:x2]
                        blurred_roi = cv2.GaussianBlur(roi, (51, 51), 30)
                        frame[y1:y2, x1:x2] = blurred_roi
        
        # Process results from second model (handgun/knife)
        for result in results_hk:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    
                    if conf > confidence_threshold and cls < len(self.handgun_knife_classes):
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        # Apply blur to the detected region
                        roi = frame[y1:y2, x1:x2]
                        blurred_roi = cv2.GaussianBlur(roi, (51, 51), 30)
                        frame[y1:y2, x1:x2] = blurred_roi
        
        return frame
    
    def process_video(self, input_path, output_path):
        """Process a video file"""
        # Open the video file
        cap = cv2.VideoCapture(input_path)
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Define codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process each frame
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process the frame
            processed_frame = self.process_frame(frame)
            
            # Write the processed frame
            out.write(processed_frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames")
        
        # Release everything
        cap.release()
        out.release()
        print(f"Video processing complete. Output saved to {output_path}")

# Test the combined model
if __name__ == "__main__":
    sg = StreamGuard()
    
    # Test on a sample image first
    test_image = "/home/jonathanbackues/weapon_detection/val/images/Handgun_81.jpeg"
    if os.path.exists(test_image):
        print("Testing on sample image...")
        image = cv2.imread(test_image)
        processed = sg.process_frame(image)
        cv2.imwrite("test_result.jpg", processed)
        print("Test completed! Check test_result.jpg")
    else:
        print("Test image not found")
