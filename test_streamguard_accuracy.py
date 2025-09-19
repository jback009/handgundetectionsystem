import cv2
import numpy as np
from ultralytics import YOLO
import os
import time
import argparse
from collections import defaultdict
import xml.etree.ElementTree as ET

class StreamGuardTester:
    def __init__(self):
        # Load the same models as your main script
        self.model_weapons = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/weapon_detector_6class/weights/best.pt')
        self.model_handgun_knife = YOLO('/home/jonathanbackues/StreamGuard/runs/detect/handgun_knife_detector/weights/best.pt')
        
        # Define weapon and non-weapon categories based on filename prefixes
        self.weapon_prefixes = ['knife', 'sharpenKnife', 'pistola', 'pistol']
        self.non_weapon_prefixes = ['tarjeta', 'smartphone', 'monedero']
        
        print("StreamGuard Tester initialized!")
    
    def parse_filename(self, filename):
        """Parse filename to determine if it contains a weapon and what type"""
        filename_lower = filename.lower()
        
        for weapon_prefix in self.weapon_prefixes:
            if filename_lower.startswith(weapon_prefix.lower()):
                return True, weapon_prefix  # Is weapon, weapon type
        
        for non_weapon_prefix in self.non_weapon_prefixes:
            if filename_lower.startswith(non_weapon_prefix.lower()):
                return False, non_weapon_prefix  # Not weapon, object type
        
        return None, "unknown"  # Couldn't determine
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union for two bounding boxes"""
        # box format: [x1, y1, x2, y2]
        x1_i = max(box1[0], box2[0])
        y1_i = max(box1[1], box2[1])
        x2_i = min(box1[2], box2[2])
        y2_i = min(box1[3], box2[3])
        
        # Calculate intersection area
        intersection_area = max(0, x2_i - x1_i) * max(0, y2_i - y1_i)
        
        # Calculate union area
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - intersection_area
        
        return intersection_area / union_area if union_area > 0 else 0
    
    def process_image(self, image_path, confidence_threshold=0.4):
        """Process a single image and return detection results"""
        if not os.path.exists(image_path):
            return None
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        # Parse filename to get ground truth
        filename = os.path.basename(image_path)
        has_weapon_gt, weapon_type = self.parse_filename(filename)
        
        # Run detection
        detected_objects = []
        
        # Process with first model (6 weapons)
        results_weapons = self.model_weapons(image)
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
                            'bbox': (x1, y1, x2, y2),
                            'model': '6class'
                        })
        
        # Process with second model (handgun/knife)
        results_hk = self.model_handgun_knife(image)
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
                            'bbox': (x1, y1, x2, y2),
                            'model': 'handgun_knife'
                        })
        
        # Determine if weapon was detected
        weapon_detected = len(detected_objects) > 0
        
        return {
            'filename': filename,
            'has_weapon_gt': has_weapon_gt,
            'weapon_type_gt': weapon_type,
            'weapon_detected': weapon_detected,
            'detections': detected_objects,
            'correct_detection': weapon_detected == has_weapon_gt if has_weapon_gt is not None else None
        }
    
    def test_directory(self, test_dir, confidence_threshold=0.4, output_dir=None):
        """Test all images in a directory"""
        if not os.path.exists(test_dir):
            print(f"Error: Test directory '{test_dir}' not found!")
            return None
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [f for f in os.listdir(test_dir) 
                      if any(f.lower().endswith(ext) for ext in image_extensions)]
        
        if not image_files:
            print(f"No images found in '{test_dir}'")
            return None
        
        results = []
        stats = defaultdict(int)
        weapon_type_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
        
        print(f"Testing {len(image_files)} images with confidence threshold {confidence_threshold}...")
        
        for i, image_file in enumerate(image_files):
            image_path = os.path.join(test_dir, image_file)
            result = self.process_image(image_path, confidence_threshold)
            
            if result is None:
                continue
            
            results.append(result)
            
            # Update statistics
            if result['has_weapon_gt'] is not None:
                if result['has_weapon_gt']:
                    if result['weapon_detected']:
                        stats['true_positives'] += 1
                        weapon_type_stats[result['weapon_type_gt']]['tp'] += 1
                    else:
                        stats['false_negatives'] += 1
                        weapon_type_stats[result['weapon_type_gt']]['fn'] += 1
                else:
                    if result['weapon_detected']:
                        stats['false_positives'] += 1
                    else:
                        stats['true_negatives'] += 1
            
            # Print progress
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(image_files)} images")
        
        # Calculate metrics
        total_tests = stats['true_positives'] + stats['false_positives'] + stats['false_negatives'] + stats['true_negatives']
        
        if stats['true_positives'] + stats['false_positives'] > 0:
            precision = stats['true_positives'] / (stats['true_positives'] + stats['false_positives'])
        else:
            precision = 0
        
        if stats['true_positives'] + stats['false_negatives'] > 0:
            recall = stats['true_positives'] / (stats['true_positives'] + stats['false_negatives'])
        else:
            recall = 0
        
        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0
        
        accuracy = (stats['true_positives'] + stats['true_negatives']) / total_tests if total_tests > 0 else 0
        
        # Generate report
        report = {
            'total_images': len(results),
            'total_tests': total_tests,
            'true_positives': stats['true_positives'],
            'false_positives': stats['false_positives'],
            'false_negatives': stats['false_negatives'],
            'true_negatives': stats['true_negatives'],
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': accuracy,
            'weapon_type_stats': dict(weapon_type_stats),
            'detailed_results': results
        }
        
        return report
    
    def print_report(self, report):
        """Print a comprehensive test report"""
        print("\n" + "="*60)
        print("STREAMGUARD ACCURACY TEST REPORT")
        print("="*60)
        
        print(f"\nOverall Statistics:")
        print(f"Total images processed: {report['total_images']}")
        print(f"Valid tests: {report['total_tests']}")
        print(f"True Positives: {report['true_positives']}")
        print(f"False Positives: {report['false_positives']}")
        print(f"False Negatives: {report['false_negatives']}")
        print(f"True Negatives: {report['true_negatives']}")
        
        print(f"\nPerformance Metrics:")
        print(f"Accuracy: {report['accuracy']:.3f}")
        print(f"Precision: {report['precision']:.3f}")
        print(f"Recall: {report['recall']:.3f}")
        print(f"F1 Score: {report['f1_score']:.3f}")
        
        print(f"\nWeapon Type Breakdown:")
        for weapon_type, stats in report['weapon_type_stats'].items():
            total = stats['tp'] + stats['fn'] + stats['fp']
            if total > 0:
                precision = stats['tp'] / (stats['tp'] + stats['fp']) if (stats['tp'] + stats['fp']) > 0 else 0
                recall = stats['tp'] / (stats['tp'] + stats['fn']) if (stats['tp'] + stats['fn']) > 0 else 0
                print(f"  {weapon_type}: TP={stats['tp']}, FP={stats['fp']}, FN={stats['fn']}, "
                      f"Precision={precision:.3f}, Recall={recall:.3f}")

def main():
    parser = argparse.ArgumentParser(description='Test StreamGuard accuracy on Sohas weapon dataset')
    parser.add_argument('--test_dir', required=True, 
                       help='Path to images_test directory from Sohas dataset')
    parser.add_argument('--confidence', type=float, default=0.4,
                       help='Confidence threshold for detection (default: 0.4)')
    parser.add_argument('--output', help='Output directory for detailed results (optional)')
    
    args = parser.parse_args()
    
    tester = StreamGuardTester()
    report = tester.test_directory(args.test_dir, args.confidence, args.output)
    
    if report:
        tester.print_report(report)
        
        # Save detailed results if output directory specified
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            import json
            with open(os.path.join(args.output, 'detailed_results.json'), 'w') as f:
                json.dump(report, f, indent=2)
            print(f"\nDetailed results saved to {os.path.join(args.output, 'detailed_results.json')}")
    else:
        print("Testing failed!")

if __name__ == "__main__":
    main()