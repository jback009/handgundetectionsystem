import cv2
import numpy as np
import os
import xml.etree.ElementTree as ET
from ultralytics import YOLO
import argparse
import time
import csv

class StreamGuardTester:
    def __init__(self, model_path):
        # Load the trained model
        self.model = YOLO(model_path)
        
        # Define class mappings
        self.weapon_classes = ['knife', 'pistol', 'pistola', 'sharpenKnife']
        self.non_weapon_classes = ['billete', 'smartphone', 'tarjeta', 'monedero']
        
        # Class ID to name mapping (based on your dataset.yaml)
        self.id_to_class = {
            0: 'billete',
            1: 'smartphone', 
            2: 'tarjeta',
            3: 'monedero',
            4: 'knife',
            5: 'pistol',
            6: 'pistola',
            7: 'sharpenKnife'
        }
        
        print(f"StreamGuard Tester initialized with model: {model_path}")
    
    def process_frame(self, frame, confidence_threshold=0.4):
        """Process a single frame and return detection info"""
        detected_objects = []
        
        # Process with the model
        results = self.model(frame)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    if conf > confidence_threshold:
                        cls_id = int(box.cls[0].item())
                        cls_name = self.id_to_class.get(cls_id, f"class_{cls_id}")
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        detected_objects.append({
                            'class_id': cls_id,
                            'class_name': cls_name,
                            'confidence': conf,
                            'location': (x1, y1, x2, y2),
                            'is_weapon': cls_name in self.weapon_classes
                        })
        
        return detected_objects
    
    def parse_image_class(self, filename):
        """Parse the image filename to determine if it contains a weapon"""
        filename_lower = filename.lower()
        
        for weapon in self.weapon_classes:
            if weapon in filename_lower:
                return weapon, True
        
        for non_weapon in self.non_weapon_classes:
            if non_weapon in filename_lower:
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
                
                # Map object names to our class names
                if name.lower() in ['gun', 'handgun', 'firearm']:
                    name = 'pistol'
                elif name.lower() in ['knife', 'blade']:
                    name = 'knife'
                
                boxes.append({
                    'class': name,
                    'bbox': [xmin, ymin, xmax, ymax],
                    'is_weapon': name in self.weapon_classes
                })
            
            return boxes
        except Exception as e:
            print(f"Error parsing XML {xml_path}: {e}")
            return []
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union (IoU) between two bounding boxes"""
        # Convert to [x1, y1, x2, y2] format if needed
        if len(box1) == 4 and len(box2) == 4:
            # Extract coordinates
            x1_1, y1_1, x2_1, y2_1 = box1
            x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
            x_left = max(x1_1, x1_2)
            y_top = max(y1_1, y1_2)
            x_right = min(x2_1, x2_2)
            y_bottom = min(y2_1, y2_2)
        
            if x_right < x_left or y_bottom < y_top:
                return 0.0
            
            intersection_area = (x_right - x_left) * (y_bottom - y_top)
        
            # Calculate union area
            box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
            box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
            union_area = box1_area + box2_area - intersection_area
        
            return intersection_area / union_area if union_area > 0 else 0
        return 0

    
    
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
        
        # Per-class statistics
        class_stats = {cls: {'tp': 0, 'fp': 0, 'fn': 0} for cls in self.id_to_class.values()}
        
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
                
                # Process image with model
                detections = self.process_frame(image, confidence_threshold)
                
                # Count this image
                total_images += 1
                
                # Check if we have any weapon detections
                weapon_detections = [d for d in detections if d['is_weapon']]
                has_weapon_detections = len(weapon_detections) > 0
                
                # Evaluate detection accuracy
                if is_weapon:
                    if has_weapon_detections:
                        true_positives += 1
                        
                        # Calculate IoU for each detection
                        for detection in weapon_detections:
                            det_box = detection['location']
                            best_iou = 0
                            for gt_box in gt_boxes:
                                if gt_box['is_weapon']:  # Only compare with weapon ground truths
                                    iou = self.calculate_iou(det_box, gt_box['bbox'])
                                    if iou > best_iou:
                                        best_iou = iou
                            
                            if best_iou > iou_threshold:
                                total_iou += best_iou
                                iou_count += 1
                                # Update class statistics
                                cls_name = detection['class_name']
                                if cls_name in class_stats:
                                    class_stats[cls_name]['tp'] += 1
                    else:
                        false_negatives += 1
                        # Update class statistics for missed detections
                        for gt_box in gt_boxes:
                            if gt_box['is_weapon'] and gt_box['class'] in class_stats:
                                class_stats[gt_box['class']]['fn'] += 1
                else:
                    if has_weapon_detections:
                        false_positives += 1
                        # Update class statistics for false alarms
                        for detection in weapon_detections:
                            cls_name = detection['class_name']
                            if cls_name in class_stats:
                                class_stats[cls_name]['fp'] += 1
                    else:
                        true_negatives += 1
                
                # Store detailed results
                detailed_results.append({
                    'image': img_file,
                    'class': img_class,
                    'is_weapon': is_weapon,
                    'detected': has_weapon_detections,
                    'num_detections': len(weapon_detections),
                    'gt_boxes': len([b for b in gt_boxes if b['is_weapon']])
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
        
        # Calculate per-class precision and recall
        for cls, stats in class_stats.items():
            tp, fp, fn = stats['tp'], stats['fp'], stats['fn']
            stats['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            stats['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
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
            'class_stats': class_stats,
            'detailed_results': detailed_results
        }
        
        return metrics

def main():
    parser = argparse.ArgumentParser(description='Test StreamGuard model accuracy')
    parser.add_argument('--model', required=True, help='Path to trained model weights')
    parser.add_argument('--images_dir', required=True, help='Path to test images directory')
    parser.add_argument('--annotations_dir', required=True, help='Path to test annotations directory')
    parser.add_argument('--confidence', type=float, default=0.4, 
                       help='Confidence threshold for detection (default: 0.4)')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                       help='IoU threshold for considering a detection correct (default: 0.5)')
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found!")
        return
        
    if not os.path.exists(args.images_dir):
        print(f"Error: Images directory '{args.images_dir}' not found!")
        return
        
    if not os.path.exists(args.annotations_dir):
        print(f"Error: Annotations directory '{args.annotations_dir}' not found!")
        return
    
    # Initialize tester with your trained model
    tester = StreamGuardTester(args.model)
    
    print("=== StreamGuard Accuracy Test ===")
    print(f"Testing model: {args.model}")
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
    
    # Print per-class statistics
    print(f"\n=== Per-Class Statistics ===")
    for cls, stats in metrics['class_stats'].items():
        if stats['tp'] + stats['fp'] + stats['fn'] > 0:  # Only show classes with data
            print(f"{cls}: Precision={stats['precision']:.3f}, Recall={stats['recall']:.3f}, "
                  f"TP={stats['tp']}, FP={stats['fp']}, FN={stats['fn']}")
    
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