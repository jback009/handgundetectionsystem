import cv2
import numpy as np
import os
import xml.etree.ElementTree as ET
from ultralytics import YOLO
import argparse
import time
import csv

class ConfidenceOptimizer:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.pistol_classes = ['pistol', 'pistola', 'gun', 'handgun', 'firearm']
    
    def evaluate_threshold(self, images_dir, annotations_dir, confidence_threshold, iou_threshold=0.5):
        """Evaluate model performance at a specific confidence threshold"""
        total_images = 0
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        total_iou = 0
        iou_count = 0
        
        image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in image_files:
            img_class, has_pistol = self.parse_image_class(img_file)
            if not has_pistol and 'knife' in img_class:
                continue  # Skip knife images for pistol-only test
                
            img_path = os.path.join(images_dir, img_file)
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            xml_file = os.path.splitext(img_file)[0] + '.xml'
            xml_path = os.path.join(annotations_dir, xml_file)
            gt_boxes = self.parse_xml_annotation(xml_path)
            
            detections = self.process_frame(image, confidence_threshold)
            has_pistol_detections = len(detections) > 0
            
            total_images += 1
            
            if has_pistol:
                if has_pistol_detections:
                    true_positives += 1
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
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        mean_iou = total_iou / iou_count if iou_count > 0 else 0
        
        return {
            'threshold': confidence_threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'mean_iou': mean_iou,
            'tp': true_positives,
            'fp': false_positives,
            'fn': false_negatives,
            'tn': true_negatives
        }
    
    def find_optimal_threshold(self, images_dir, annotations_dir, min_threshold=0.1, max_threshold=0.9, step=0.05):
        """Find the confidence threshold that maximizes F1 score"""
        best_f1 = 0
        best_threshold = min_threshold
        results = []
        
        thresholds = np.arange(min_threshold, max_threshold + step, step)
        print(f"Testing {len(thresholds)} confidence thresholds from {min_threshold} to {max_threshold}")
        
        for threshold in thresholds:
            result = self.evaluate_threshold(images_dir, annotations_dir, threshold)
            results.append(result)
            
            print(f"Threshold {threshold:.2f}: Precision={result['precision']:.3f}, "
                  f"Recall={result['recall']:.3f}, F1={result['f1_score']:.3f}")
            
            if result['f1_score'] > best_f1:
                best_f1 = result['f1_score']
                best_threshold = threshold
        
        # Refine search around the best threshold
        print(f"\nRefining search around best threshold: {best_threshold:.2f}")
        refine_thresholds = np.arange(max(min_threshold, best_threshold - step/2), 
                                     min(max_threshold, best_threshold + step/2), 
                                     step/5)
        
        for threshold in refine_thresholds:
            result = self.evaluate_threshold(images_dir, annotations_dir, threshold)
            results.append(result)
            
            print(f"Threshold {threshold:.2f}: Precision={result['precision']:.3f}, "
                  f"Recall={result['recall']:.3f}, F1={result['f1_score']:.3f}")
            
            if result['f1_score'] > best_f1:
                best_f1 = result['f1_score']
                best_threshold = threshold
        
        # Sort results by threshold
        results.sort(key=lambda x: x['threshold'])
        
        return best_threshold, best_f1, results
    
    # Helper methods (same as before)
    def parse_image_class(self, filename):
        filename_lower = filename.lower()
        has_pistol = any(pistol_class in filename_lower for pistol_class in self.pistol_classes)
        for pistol_class in self.pistol_classes:
            if pistol_class in filename_lower:
                return pistol_class, has_pistol
        non_pistol_classes = ['billete', 'smartphone', 'tarjeta', 'monedero']
        for non_pistol in non_pistol_classes:
            if non_pistol in filename_lower:
                return non_pistol, False
        return "unknown", False
    
    def parse_xml_annotation(self, xml_path):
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
                is_pistol = any(pistol_class in name for pistol_class in self.pistol_classes)
                if is_pistol:
                    boxes.append({'class': name, 'bbox': [xmin, ymin, xmax, ymax]})
            return boxes
        except:
            return []
    
    def process_frame(self, frame, confidence_threshold):
        detections = []
        results = self.model(frame)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf[0].item()
                    if conf > confidence_threshold:
                        cls_id = int(box.cls[0].item())
                        cls_name = self.model.names[cls_id].lower()
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        is_pistol = any(pistol_class in cls_name for pistol_class in self.pistol_classes)
                        if is_pistol:
                            detections.append({'class_name': cls_name, 'confidence': conf, 'location': (x1, y1, x2, y2)})
        return detections
    
    def calculate_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0

def main():
    parser = argparse.ArgumentParser(description='Find optimal confidence threshold for F1 score')
    parser.add_argument('--model', required=True, help='Path to handgun model weights')
    parser.add_argument('--images_dir', required=True, help='Path to test images directory')
    parser.add_argument('--annotations_dir', required=True, help='Path to test annotations directory')
    parser.add_argument('--min_threshold', type=float, default=0.1, help='Minimum confidence threshold to test')
    parser.add_argument('--max_threshold', type=float, default=0.9, help='Maximum confidence threshold to test')
    parser.add_argument('--step', type=float, default=0.05, help='Step size for threshold testing')
    
    args = parser.parse_args()
    
    optimizer = ConfidenceOptimizer(args.model)
    best_threshold, best_f1, all_results = optimizer.find_optimal_threshold(
        args.images_dir, args.annotations_dir, args.min_threshold, args.max_threshold, args.step
    )
    
    print(f"\n=== Optimal Threshold Found ===")
    print(f"Best confidence threshold: {best_threshold:.3f}")
    print(f"Best F1 score: {best_f1:.3f}")
    
    # Save results to CSV
    csv_file = "threshold_optimization.csv"
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Threshold', 'Precision', 'Recall', 'F1_Score', 'Mean_IoU', 'TP', 'FP', 'FN', 'TN'])
        for result in all_results:
            writer.writerow([
                result['threshold'],
                result['precision'],
                result['recall'],
                result['f1_score'],
                result['mean_iou'],
                result['tp'],
                result['fp'],
                result['fn'],
                result['tn']
            ])
    
    print(f"Detailed results saved to: {csv_file}")

if __name__ == "__main__":
    main()