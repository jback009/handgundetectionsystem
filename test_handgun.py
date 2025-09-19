import cv2
import numpy as np
import os
import xml.etree.ElementTree as ET
from ultralytics import YOLO
import argparse
import time
import csv

class HandgunTester:
    def __init__(self, model_path):
        # Load the handgun/knife model only
        self.model = YOLO(model_path)
        
        # Define pistol classes to look for
        self.pistol_classes = ['pistol', 'pistola', 'gun', 'handgun', 'firearm']
        
        print(f"Handgun Tester initialized with model: {model_path}")
    
    def process_frame(self, frame, confidence_threshold=0.4):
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
                        # Get class name from model (may vary based on training)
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
    
    def parse_image_class(self, filename):
        """Parse the image filename to determine if it contains a pistol"""
        filename_lower = filename.lower()
        
        # Check for pistol images
        has_pistol = any(pistol_class in filename_lower for pistol_class in self.pistol_classes)
        
        # Get the specific class name
        for pistol_class in self.pistol_classes:
            if pistol_class in filename_lower:
                return pistol_class, has_pistol
                
        # If no pistol found, check if it's a non-pistol image
        non_pistol_classes = ['knife', 'sharpenknife', 'billete', 'smartphone', 'tarjeta', 'monedero']
        for non_pistol in non_pistol_classes:
            if non_pistol in filename_lower:
                return non_pistol, False
                
        # If we can't determine, assume it's not a pistol
        return "unknown", False
    
    def parse_xml_annotation(self, xml_path):
        """Parse XML annotation file to get ground truth pistol bounding boxes"""
        if not os.path.exists(xml_path):
            return []
        
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            boxes = []
            for obj in root.findall('object'):
                name = obj.find('name').text.lower()
                bndbox = obj.find('bndbox')
                xmin = int(bndbox.find('xmin').text)
                ymin = int(bndbox.find('ymin').text)
                xmax = int(bndbox.find('xmax').text)
                ymax = int(bndbox.find('ymax').text)
                
                # Check if this is a pistol annotation
                is_pistol = any(pistol_class in name for pistol_class in self.pistol_classes)
                
                if is_pistol:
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
    
    def test_pistol_detection(self, images_dir, annotations_dir, confidence_threshold=0.4, iou_threshold=0.5):
        """Test the model on pistol detection only"""
        # Get all image files
        image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        # Filter for pistol and non-pistol images
        pistol_images = []
        non_pistol_images = []
        
        for img_file in image_files:
            img_class, has_pistol = self.parse_image_class(img_file)
            if has_pistol:
                pistol_images.append(img_file)
            else:
                # Only include non-pistol images that don't contain other weapons
                if 'knife' not in img_class and 'sharpen' not in img_class:
                    non_pistol_images.append(img_file)
        
        # Select a balanced test set
        test_images = pistol_images + non_pistol_images[:min(len(non_pistol_images), len(pistol_images)*2)]
        
        print(f"Testing on {len(test_images)} images ({len(pistol_images)} pistol, {len(non_pistol_images)} non-pistol)")
        print("Press Ctrl+C to stop testing early")
        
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
        
        try:
            for img_file in test_images:
                # Parse image class from filename
                img_class, has_pistol = self.parse_image_class(img_file)
                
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
                
                # Check if we have any pistol detections
                has_pistol_detections = len(detections) > 0
                
                # Evaluate detection accuracy
                if has_pistol:
                    if has_pistol_detections:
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
                    if has_pistol_detections:
                        false_positives += 1
                    else:
                        true_negatives += 1
                
                # Store detailed results
                detailed_results.append({
                    'image': img_file,
                    'class': img_class,
                    'has_pistol': has_pistol,
                    'detected': has_pistol_detections,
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
            'pistol_images': len(pistol_images),
            'non_pistol_images': len(non_pistol_images),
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
    parser = argparse.ArgumentParser(description='Test Handgun Detection Accuracy')
    parser.add_argument('--model', required=True, help='Path to handgun model weights')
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
    
    # Initialize tester with your handgun model
    tester = HandgunTester(args.model)
    
    print("=== Handgun Detection Accuracy Test ===")
    print(f"Testing model: {args.model}")
    print(f"Testing on dataset: {args.images_dir}")
    
    # Run the test
    start_time = time.time()
    metrics = tester.test_pistol_detection(
        args.images_dir, 
        args.annotations_dir, 
        args.confidence, 
        args.iou_threshold
    )
    testing_time = time.time() - start_time
    
    # Print results
    print(f"\n=== Test Results ===")
    print(f"Total images processed: {metrics['total_images']}")
    print(f"Pistol images: {metrics['pistol_images']}")
    print(f"Non-pistol images: {metrics['non_pistol_images']}")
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
    csv_file = "handgun_test_results.csv"
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Image', 'Class', 'Has Pistol', 'Detected', 'Num Detections', 'GT Boxes'])
        for result in metrics['detailed_results']:
            writer.writerow([
                result['image'],
                result['class'],
                result['has_pistol'],
                result['detected'],
                result['num_detections'],
                result['gt_boxes']
            ])
    
    print(f"\nDetailed results saved to: {csv_file}")

if __name__ == "__main__":
    main()