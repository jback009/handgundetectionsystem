import cv2
import numpy as np
import argparse
from ultralytics import YOLO
import os

class HandgunVideoProcessor:
    def __init__(self, model_path='/home/jonathanbackues/StreamGuard/runs/detect/handgun_knife_detector/weights/best.pt'):
        # Load the handgun/knife model
        self.model = YOLO(model_path)
        
        # Define pistol classes to look for
        self.pistol_classes = ['pistol', 'pistola', 'gun', 'handgun', 'firearm']
        
        print(f"Handgun Video Processor initialized with model: {model_path}")
    
    def process_frame(self, frame, confidence_threshold=0.675):
        """Process a single frame and return pistol detection info"""
        detected_pistols = []
        
        # Process with the model
        results = self.model(frame)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    if conf > confidence_threshold:
                        cls_id = int(box.cls[0].item())
                        # Get class name from model
                        cls_name = self.model.names[cls_id].lower()
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        # Check if this is a pistol-like detection
                        is_pistol = any(pistol_class in cls_name for pistol_class in self.pistol_classes)
                        
                        if is_pistol:
                            detected_pistols.append({
                                'class_id': cls_id,
                                'class_name': cls_name,
                                'confidence': conf,
                                'location': (x1, y1, x2, y2)
                            })
        
        return detected_pistols
    
    def blur_detections(self, frame, detections, blur_strength=30):
        """Apply blur to detected pistol regions"""
        blurred_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['location']
            
            # Extract the region of interest
            roi = frame[y1:y2, x1:x2]
            
            # Apply blur to the region
            blurred_roi = cv2.blur(roi, (blur_strength, blur_strength))
            
            # Replace the original region with the blurred one
            blurred_frame[y1:y2, x1:x2] = blurred_roi
            
            # Optional: Add a border around the blurred area
            cv2.rectangle(blurred_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        return blurred_frame
    
    def process_video(self, input_video_path, output_video_path, confidence_threshold=0.675):
        """Process the entire video and save the output"""
        # Open the input video
        cap = cv2.VideoCapture(input_video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {input_video_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Define the codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        print(f"Processing video: {input_video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")
        
        frame_count = 0
        detection_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process the frame
            detections = self.process_frame(frame, confidence_threshold)
            
            if detections:
                detection_count += 1
                # Apply blur to detections
                frame = self.blur_detections(frame, detections)
            
            # Write the processed frame to output video
            out.write(frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames")
        
        # Release everything
        cap.release()
        out.release()
        
        print(f"Processing complete. Detected handguns in {detection_count} frames.")
        print(f"Output saved to: {output_video_path}")
        
        return True

def main():
    parser = argparse.ArgumentParser(description='Detect and blur handguns in videos')
    parser.add_argument('--input', required=True, help='Path to input video file')
    parser.add_argument('--output', required=True, help='Path to output video file')
    parser.add_argument('--confidence', type=float, default=0.675, 
                       help='Confidence threshold for detection (default: 0.675)')
    
    args = parser.parse_args()
    
    # Validate input path
    if not os.path.exists(args.input):
        print(f"Error: Input video '{args.input}' not found!")
        return
    
    # Initialize processor with the handgun model
    processor = HandgunVideoProcessor()
    
    # Process the video
    success = processor.process_video(args.input, args.output, args.confidence)
    
    if success:
        print("Video processing completed successfully!")
    else:
        print("Video processing failed!")

if __name__ == "__main__":
    main()