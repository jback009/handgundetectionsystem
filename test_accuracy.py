import cv2
import numpy as np
import os
import xml.etree.ElementTree as ET
from ultralytics import YOLO
import argparse
import time
import csv

class StreamGuardTester:
    def __init__(self, model_weights_path1, model_weights_path2):
        # Load both models directly
        self.model_weapons = YOLO(model_weights_path1)
        self.model_handgun_knife = YOLO(model_weights_path2)
        
        # Define weapon classes
        self.weapon_classes = ['knife', 'sharpenKnife', 'pistola', 'pistol']
        self.non_weapon_classes = ['tarjeta', 'smartphone', 'monedero']
        
        print("StreamGuard Tester initialized successfully!")
    
    def process_frame(self, frame, confidence_threshold=0.4):
        """Process a single frame with both models and return detection info"""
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
                        
                        detected_objects.append({
                            'type': 'handgun_knife',
                            'class': cls,
                            'confidence': conf,
                            'location': (x1, y1, x2, y2)
                        })
        
        return detected_objects
    
    def parse_image_class(self, filename):
        """Parse the image filename to determine if it contains a weapon"""
        # Try to find the first part of the filename that matches a known class
        for weapon in self.weapon_classes:
            if weapon in filename:
                return weapon, True
        
        for non_weapon in self.non_weapon_classes:
            if non_weapon in filename:
                return non_weapon, False
                
        # If we can't determine, assume it's not a weapon
        return "unknown", False
    
    def parse_xml_annotation(self, xml_path):
        """Parse XML annotation file to get ground truth bounding boxes"""
        if not os.path.exists(xml_path):
            return []
        
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            boxes = []
            for obj in root.findall('object'):
                name = obj.find('name').text
                bndbox = obj.find('bndbox')
                xmin = int(bndbox.find('xmin').text)
                ymin = int(bndbox.find('ymin').text)
                xmax = int(bndbox.find('xmax').text)
                ymax = int(bndbox.find('ymax').text)
                boxes.append({
                    'class': name,
                    'bbox': [xmin, ymin, xmax, ymax]
                })
            
            return boxes
        except Exception as e:
            print(f"Error parsing XML {xml_path}: {e}")
            return []
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union (IoU) between two bounding boxes"""
        # Determine coordinates of intersection rectangle
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        # Calculate area of intersection
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Calculate area of both boxes
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        # Calculate union area
        union = area1 + area2 - intersection
        
        # Avoid division by zero
        if union == 0:
            return 0
            
        return intersection / union
    
    def test_on_dataset(self, images_dir, annotations_dir, confidence_threshold=0.4, iou_threshold=0.5):
        """Test the model on the dataset and return accuracy metrics"""
        # Get all image files
        image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        # Initialize counters
        total_images = 0
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        total_iou = 0
        iou_count = 0
        
        # For detailed results
        detailed_results = []
        
        print(f"Testing on {len(image_files)} images...")
        print("Press Ctrl+C to stop testing early")
        
        try:
            for img_file in image_files:
                # Parse image class from filename
                img_class, is_weapon = self.parse_image_class(img_file)
                
                # Load image
                img_path = os.path.join(images_dir, img_file)
                image = cv2.imread(img_path)
                if image is None:
                    print(f"Could not load image: {img_file}")
                    continue
                
                # Get ground truth boxes from XML
                xml_file = os.path.splitext(img_file)[0] + '.xml'
                xml_path = os.path.join(annotations_dir, xml_file)
                gt_boxes = self.parse_xml_annotation(xml_path)
                
                # Process image with models
                detections = self.process_frame(image, confidence_threshold)
                
                # Count this image
                total_images += 1
                
                # Check if we have any detections
                has_detections = len(detections) > 0
                
                # Evaluate detection accuracy
                if is_weapon:
                    if has_detections:
                        true_positives += 1
                        
                        # Calculate IoU for each detection
                        for detection in detections:
                            det_box = detection['location']
                            best_iou = 0
                            for gt_box in gt_boxes:
                                iou = self.calculate_iou(det_box, gt_box['bbox'])
                                if iou > best_iou:
                                    best_iou = iou
                            
                            if best_iou > iou_threshold:
                                total_iou += best_iou
                                iou_count += 1
                    else:
                        false_negatives += 1
                else:
                    if has_detections:
                        false_positives += 1
                    else:
                        true_negatives += 1
                
                # Store detailed results
                detailed_results.append({
                    'image': img_file,
                    'class': img_class,
                    'is_weapon': is_weapon,
                    'detected': has_detections,
                    'num_detections': len(detections),
                    'gt_boxes': len(gt_boxes)
                })
                
                if total_images % 10 == 0:
                    print(f"Processed {total_images} images...")
                    
        except KeyboardInterrupt:
            print("\nTesting interrupted by user")
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (true_positives + true_negatives) / total_images if total_images > 0 else 0
        mean_iou = total_iou / iou_count if iou_count > 0 else 0
        
        metrics = {
            'total_images': total_images,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'true_negatives': true_negatives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': accuracy,
            'mean_iou': mean_iou,
            'detailed_results': detailed_results
        }
        
        return metrics

def main():
    parser = argparse.ArgumentParser(description='StreamGuard Accuracy Tester')
    parser.add_argument('--images_dir', required=True, help='Path to test images directory')
    parser.add_argument('--annotations_dir', required=True, help='Path to test annotations directory')
    parser.add_argument('--confidence', type=float, default=0.4, 
                       help='Confidence threshold for detection (default: 0.4)')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                       help='IoU threshold for considering a detection correct (default: 0.5)')
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.images_dir):
        print(f"Error: Images directory '{args.images_dir}' not found!")
        return
        
    if not os.path.exists(args.annotations_dir):
        print(f"Error: Annotations directory '{args.annotations_dir}' not found!")
        return
    
    # Initialize tester with your model paths
    tester = StreamGuardTester(
        '/home/jonathanbackues/StreamGuard/runs/detect/weapon_detector_6class/weights/best.pt',
        '/home/jonathanbackues/StreamGuard/runs/detect/handgun_knife_detector/weights/best.pt'
    )
    
    print("=== StreamGuard Accuracy Test ===")
    print(f"Testing on dataset: {args.images_dir}")
    
    # Run the test
    start_time = time.time()
    metrics = tester.test_on_dataset(
        args.images_dir, 
        args.annotations_dir, 
        args.confidence, 
        args.iou_threshold
    )
    testing_time = time.time() - start_time
    
    # Print results
    print(f"\n=== Test Results ===")
    print(f"Total images processed: {metrics['total_images']}")
    print(f"True Positives: {metrics['true_positives']}")
    print(f"False Positives: {metrics['false_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")
    print(f"True Negatives: {metrics['true_negatives']}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Mean IoU: {metrics['mean_iou']:.4f}")
    print(f"Testing time: {testing_time:.2f} seconds")
    
    # Save detailed results to CSV
    csv_file = "streamguard_test_results.csv"
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Image', 'Class', 'Is Weapon', 'Detected', 'Num Detections', 'GT Boxes'])
        for result in metrics['detailed_results']:
            writer.writerow([
                result['image'],
                result['class'],
                result['is_weapon'],
                result['detected'],
                result['num_detections'],
                result['gt_boxes']
            ])
    
    print(f"\nDetailed results saved to: {csv_file}")

if __name__ == "__main__":
    main()