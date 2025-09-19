import cv2
import numpy as np
from ultralytics import YOLO
import os
import time
import argparse

class StreamGuard:
    def __init__(self):
        # Load both models
        self.model_weapons = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/weapon_detector_6class/weights/best.pt')
        self.model_handgun_knife = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/handgun_knife_detector/weights/best.pt')
        
        print("StreamGuard initialized successfully!")
        print("Weapon detection models loaded and ready")
    
    def process_frame(self, frame, confidence_threshold=0.4):
        """Process a single frame with both models and return processed frame + detection info"""
        detected_objects = []
        
        # Process with first model (6 weapons)
        results_weapons = self.model_weapons(frame)
        for result in results_weapons:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    if conf > confidence_threshold:
                        cls = int(box.cls[0].item())
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        # Apply blur
                        roi = frame[y1:y2, x1:x2]
                        blurred_roi = cv2.GaussianBlur(roi, (51, 51), 30)
                        frame[y1:y2, x1:x2] = blurred_roi
                        
                        detected_objects.append({
                            'type': 'weapon',
                            'class': cls,
                            'confidence': conf,
                            'location': (x1, y1, x2, y2)
                        })
        
        # Process with second model (handgun/knife)
        results_hk = self.model_handgun_knife(frame)
        for result in results_hk:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    if conf > confidence_threshold:
                        cls = int(box.cls[0].item())
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        # Apply blur
                        roi = frame[y1:y2, x1:x2]
                        blurred_roi = cv2.GaussianBlur(roi, (51, 51), 30)
                        frame[y1:y2, x1:x2] = blurred_roi
                        
                        detected_objects.append({
                            'type': 'handgun_knife',
                            'class': cls,
                            'confidence': conf,
                            'location': (x1, y1, x2, y2)
                        })
        
        return frame, detected_objects
    
    def process_video(self, input_path, output_path, confidence_threshold=0.4):
        """Process a video file and return statistics"""
        if not os.path.exists(input_path):
            print(f"Error: Input file '{input_path}' not found!")
            return None
            
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file {input_path}")
            return None
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"Error: Could not create output file {output_path}")
            cap.release()
            return None
        
        total_frames = 0
        frames_with_detections = 0
        total_detections = 0
        start_time = time.time()
        
        print(f"Processing video with confidence threshold: {confidence_threshold}")
        print("Press Ctrl+C to stop processing early")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                processed_frame, detections = self.process_frame(frame, confidence_threshold)
                out.write(processed_frame)
                
                total_frames += 1
                if detections:
                    frames_with_detections += 1
                    total_detections += len(detections)
                    
                if total_frames % 30 == 0:
                    print(f"Processed {total_frames} frames - Detections: {total_detections}")
                    
        except KeyboardInterrupt:
            print("\\nProcessing interrupted by user")
        
        processing_time = time.time() - start_time
        
        cap.release()
        out.release()
        
        stats = {
            'total_frames': total_frames,
            'frames_with_detections': frames_with_detections,
            'total_detections': total_detections,
            'processing_time': processing_time,
            'fps': total_frames / processing_time if processing_time > 0 else 0
        }
        
        return stats

def main():
    parser = argparse.ArgumentParser(description='StreamGuard - Multi-model weapon detection and blurring')
    parser.add_argument('--input', required=True, help='Input video file path')
    parser.add_argument('--output', required=True, help='Output video file path')
    parser.add_argument('--confidence', type=float, default=0.4, 
                       help='Confidence threshold for detection (default: 0.4)')
    
    args = parser.parse_args()
    
    # Validate confidence threshold
    if args.confidence < 0 or args.confidence > 1:
        print("Error: Confidence threshold must be between 0 and 1")
        return
    
    # Check if output directory exists, create if not
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    print("=== StreamGuard - Weapon Detection and Blurring System ===")
    sg = StreamGuard()
    
    print(f"Processing video: {args.input}")
    stats = sg.process_video(args.input, args.output, args.confidence)
    
    if stats:
        print(f"\\n=== Processing Complete ===")
        print(f"Total frames processed: {stats['total_frames']}")
        print(f"Frames with weapon detections: {stats['frames_with_detections']}")
        print(f"Total weapons detected: {stats['total_detections']}")
        print(f"Total processing time: {stats['processing_time']:.2f} seconds")
        print(f"Average FPS: {stats['fps']:.2f}")
        print(f"Protected video saved as: {args.output}")
    else:
        print("Video processing failed!")

if __name__ == "__main__":
    main()