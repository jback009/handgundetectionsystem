import cv2
import numpy as np
from ultralytics import YOLO
import os

class StreamGuard:
    def __init__(self):
        # Load only the handgun/knife model
        self.model = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/handgun_knife_detector/weights/best.pt')
        self.class_names = ['Knife', 'Handgun']
        
        print("Handgun/Knife model loaded successfully!")
        print("Specialized in detecting: Knives and Handguns")
    
    def process_frame(self, frame, confidence_threshold=0.3):
        """Process a single frame to detect and blur handguns & knives"""
        # Run inference
        results = self.model(frame)
        
        # Process results
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    
                    if conf > confidence_threshold and cls < len(self.class_names):
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        # Apply blur to the detected region
                        roi = frame[y1:y2, x1:x2]
                        blurred_roi = cv2.GaussianBlur(roi, (51, 51), 30)
                        frame[y1:y2, x1:x2] = blurred_roi
        
        return frame
    
    def process_video(self, input_path, output_path, confidence_threshold=0.3):
        """Process a video file to blur handguns and knives"""
        # Open the video file
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file {input_path}")
            return
        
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
            processed_frame = self.process_frame(frame, confidence_threshold)
            
            # Write the processed frame
            out.write(processed_frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames")
        
        # Release everything
        cap.release()
        out.release()
        print(f"Video processing complete. Output saved to {output_path}")

# Test the optimized version
if __name__ == "__main__":
    sg = StreamGuard()
    
    # Test on a sample image
    test_image = "/home/jonathanbackues/weapon_detection/val/images/Handgun_81.jpeg"
    if os.path.exists(test_image):
        print("Testing optimized model on sample image...")
        # Read the original image
        original_image = cv2.imread(test_image)
        
        # Create a copy for processing (so original remains unchanged)
        image_copy = original_image.copy()
        
        # Process the copy
        processed = sg.process_frame(image_copy, confidence_threshold=0.3)
        
        # Save both images correctly
        cv2.imwrite("optimized_result.jpg", processed)
        cv2.imwrite("original_handgun.jpg", original_image)  # Save the true original
        
        print("Optimized test completed! Check optimized_result.jpg")
        print("Original image saved as original_handgun.jpg")
    else:
        print("Test image not found")