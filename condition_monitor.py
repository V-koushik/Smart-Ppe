"""
PPE Condition Monitoring - Advanced Quality Assessment
"""
import cv2
import numpy as np
from ppe_detector import PPEDetector
from config import *
import os
from datetime import datetime
import pandas as pd

class ConditionMonitor:
    def __init__(self):
        """
        Initialize PPE condition monitoring system
        """
        self.detector = PPEDetector()
        
        # Condition assessment parameters
        self.condition_thresholds = {
            'helmet_damage': 0.3,  # Threshold for detecting helmet damage
            'vest_tear': 0.25,     # Threshold for detecting vest tears
            'mask_condition': 0.4,  # Threshold for mask condition
            'glove_integrity': 0.35 # Threshold for glove integrity
        }
        
        # Color ranges for condition assessment
        self.damage_colors = {
            'crack': [(0, 0, 0), (50, 50, 50)],      # Dark cracks
            'rust': [(0, 50, 50), (20, 255, 255)],   # Rust colors
            'dirt': [(0, 0, 100), (180, 50, 200)],   # Dirty areas
            'wear': [(100, 100, 100), (255, 255, 255)] # Worn areas
        }
    
    def assess_helmet_condition(self, frame, helmet_bbox):
        """
        Assess helmet condition for damage, cracks, or wear
        """
        x1, y1, x2, y2 = helmet_bbox
        
        # Extract helmet region
        helmet_roi = frame[y1:y2, x1:x2]
        if helmet_roi.size == 0:
            return {'condition': 'unknown', 'score': 0, 'issues': []}
        
        # Convert to different color spaces for analysis
        gray = cv2.cvtColor(helmet_roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(helmet_roi, cv2.COLOR_BGR2HSV)
        
        issues = []
        condition_score = 100
        
        # Check for cracks (dark lines)
        crack_mask = cv2.inRange(gray, 0, 50)
        crack_ratio = np.sum(crack_mask > 0) / crack_mask.size
        if crack_ratio > self.condition_thresholds['helmet_damage']:
            issues.append('cracks_detected')
            condition_score -= 30
        
        # Check for rust or discoloration
        rust_mask = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([20, 255, 255]))
        rust_ratio = np.sum(rust_mask > 0) / rust_mask.size
        if rust_ratio > 0.1:
            issues.append('discoloration')
            condition_score -= 20
        
        # Check for dirt or contamination
        dirt_mask = cv2.inRange(hsv, np.array([0, 0, 100]), np.array([180, 50, 200]))
        dirt_ratio = np.sum(dirt_mask > 0) / dirt_mask.size
        if dirt_ratio > 0.15:
            issues.append('contamination')
            condition_score -= 15
        
        # Determine overall condition
        if condition_score >= 80:
            condition = 'excellent'
        elif condition_score >= 60:
            condition = 'good'
        elif condition_score >= 40:
            condition = 'fair'
        else:
            condition = 'poor'
        
        return {
            'condition': condition,
            'score': max(0, condition_score),
            'issues': issues,
            'crack_ratio': crack_ratio,
            'rust_ratio': rust_ratio,
            'dirt_ratio': dirt_ratio
        }
    
    def assess_vest_condition(self, frame, vest_bbox):
        """
        Assess safety vest condition for tears, fading, or damage
        """
        x1, y1, x2, y2 = vest_bbox
        
        # Extract vest region
        vest_roi = frame[y1:y2, x1:x2]
        if vest_roi.size == 0:
            return {'condition': 'unknown', 'score': 0, 'issues': []}
        
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(vest_roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(vest_roi, cv2.COLOR_BGR2GRAY)
        
        issues = []
        condition_score = 100
        
        # Check for tears (irregular edges)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        if edge_density > self.condition_thresholds['vest_tear']:
            issues.append('potential_tears')
            condition_score -= 25
        
        # Check for fading (reduced color saturation)
        saturation = hsv[:, :, 1]
        avg_saturation = np.mean(saturation)
        if avg_saturation < 100:  # Low saturation indicates fading
            issues.append('fading')
            condition_score -= 20
        
        # Check for dirt or stains
        dirt_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 100]))
        dirt_ratio = np.sum(dirt_mask > 0) / dirt_mask.size
        if dirt_ratio > 0.2:
            issues.append('stains')
            condition_score -= 15
        
        # Determine overall condition
        if condition_score >= 80:
            condition = 'excellent'
        elif condition_score >= 60:
            condition = 'good'
        elif condition_score >= 40:
            condition = 'fair'
        else:
            condition = 'poor'
        
        return {
            'condition': condition,
            'score': max(0, condition_score),
            'issues': issues,
            'edge_density': edge_density,
            'avg_saturation': avg_saturation,
            'dirt_ratio': dirt_ratio
        }
    
    def assess_mask_condition(self, frame, mask_bbox):
        """
        Assess mask condition for proper fit and cleanliness
        """
        x1, y1, x2, y2 = mask_bbox
        
        # Extract mask region
        mask_roi = frame[y1:y2, x1:x2]
        if mask_roi.size == 0:
            return {'condition': 'unknown', 'score': 0, 'issues': []}
        
        # Convert to different color spaces
        gray = cv2.cvtColor(mask_roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(mask_roi, cv2.COLOR_BGR2HSV)
        
        issues = []
        condition_score = 100
        
        # Check for proper fit (symmetry)
        left_half = gray[:, :gray.shape[1]//2]
        right_half = gray[:, gray.shape[1]//2:]
        
        if left_half.size > 0 and right_half.size > 0:
            left_mean = np.mean(left_half)
            right_mean = np.mean(right_half)
            symmetry_diff = abs(left_mean - right_mean)
            
            if symmetry_diff > 30:  # Significant asymmetry
                issues.append('poor_fit')
                condition_score -= 25
        
        # Check for contamination
        contamination_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 150]))
        contamination_ratio = np.sum(contamination_mask > 0) / contamination_mask.size
        if contamination_ratio > 0.3:
            issues.append('contamination')
            condition_score -= 30
        
        # Check for wear or damage
        texture_variance = np.var(gray)
        if texture_variance < 100:  # Very uniform texture might indicate wear
            issues.append('excessive_wear')
            condition_score -= 20
        
        # Determine overall condition
        if condition_score >= 80:
            condition = 'excellent'
        elif condition_score >= 60:
            condition = 'good'
        elif condition_score >= 40:
            condition = 'fair'
        else:
            condition = 'poor'
        
        return {
            'condition': condition,
            'score': max(0, condition_score),
            'issues': issues,
            'symmetry_diff': symmetry_diff if 'symmetry_diff' in locals() else 0,
            'contamination_ratio': contamination_ratio,
            'texture_variance': texture_variance
        }
    
    def assess_glove_condition(self, frame, glove_bbox):
        """
        Assess glove condition for tears, holes, or contamination
        """
        x1, y1, x2, y2 = glove_bbox
        
        # Extract glove region
        glove_roi = frame[y1:y2, x1:x2]
        if glove_roi.size == 0:
            return {'condition': 'unknown', 'score': 0, 'issues': []}
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(glove_roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(glove_roi, cv2.COLOR_BGR2HSV)
        
        issues = []
        condition_score = 100
        
        # Check for holes (very dark areas)
        hole_mask = cv2.inRange(gray, 0, 30)
        hole_ratio = np.sum(hole_mask > 0) / hole_mask.size
        if hole_ratio > self.condition_thresholds['glove_integrity']:
            issues.append('holes_detected')
            condition_score -= 40
        
        # Check for tears (edge irregularities)
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / edges.size
        if edge_density > 0.2:
            issues.append('potential_tears')
            condition_score -= 25
        
        # Check for contamination
        contamination_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 120]))
        contamination_ratio = np.sum(contamination_mask > 0) / contamination_mask.size
        if contamination_ratio > 0.25:
            issues.append('contamination')
            condition_score -= 20
        
        # Determine overall condition
        if condition_score >= 80:
            condition = 'excellent'
        elif condition_score >= 60:
            condition = 'good'
        elif condition_score >= 40:
            condition = 'fair'
        else:
            condition = 'poor'
        
        return {
            'condition': condition,
            'score': max(0, condition_score),
            'issues': issues,
            'hole_ratio': hole_ratio,
            'edge_density': edge_density,
            'contamination_ratio': contamination_ratio
        }
    
    def assess_all_ppe_conditions(self, frame, detections):
        """
        Assess condition of all detected PPE items
        """
        condition_results = {}
        
        for detection in detections:
            class_name = detection['class']
            bbox = detection['bbox']
            
            if class_name == 'Hardhat':
                condition_results['helmet'] = self.assess_helmet_condition(frame, bbox)
            elif class_name == 'Safety Vest':
                condition_results['vest'] = self.assess_vest_condition(frame, bbox)
            elif class_name == 'Mask':
                condition_results['mask'] = self.assess_mask_condition(frame, bbox)
            # Note: Gloves are not in our current model classes, but we can add this for future models
        
        return condition_results
    
    def draw_condition_indicators(self, frame, detections, condition_results):
        """
        Draw condition indicators on the frame
        """
        annotated_frame = frame.copy()
        
        # Color coding for conditions
        condition_colors = {
            'excellent': (0, 255, 0),    # Green
            'good': (0, 255, 255),       # Yellow
            'fair': (0, 165, 255),       # Orange
            'poor': (0, 0, 255),         # Red
            'unknown': (128, 128, 128)   # Gray
        }
        
        for detection in detections:
            class_name = detection['class']
            bbox = detection['bbox']
            x1, y1, x2, y2 = bbox
            
            # Get condition for this PPE item
            condition_key = None
            if class_name == 'Hardhat':
                condition_key = 'helmet'
            elif class_name == 'Safety Vest':
                condition_key = 'vest'
            elif class_name == 'Mask':
                condition_key = 'mask'
            
            if condition_key and condition_key in condition_results:
                condition_info = condition_results[condition_key]
                condition = condition_info['condition']
                score = condition_info['score']
                issues = condition_info['issues']
                
                # Draw condition indicator
                color = condition_colors.get(condition, (128, 128, 128))
                
                # Draw condition box
                cv2.rectangle(annotated_frame, (x1, y1-30), (x2, y1), color, -1)
                cv2.putText(annotated_frame, f"{condition.upper()}: {score:.0f}%", 
                           (x1+5, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Draw issues if any
                if issues:
                    issue_text = ", ".join(issues[:2])  # Show first 2 issues
                    cv2.putText(annotated_frame, issue_text, 
                               (x1+5, y1-25), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return annotated_frame
    
    def log_condition_assessment(self, condition_results, frame_path=None):
        """
        Log condition assessment results
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'frame_path': frame_path or 'realtime',
            'assessments': condition_results
        }
        
        # Save to CSV
        csv_path = LOGS_DIR / "condition_assessment.csv"
        
        # Flatten the nested structure for CSV
        flat_entry = {'timestamp': log_entry['timestamp'], 'frame_path': log_entry['frame_path']}
        
        for ppe_type, assessment in condition_results.items():
            flat_entry[f'{ppe_type}_condition'] = assessment['condition']
            flat_entry[f'{ppe_type}_score'] = assessment['score']
            flat_entry[f'{ppe_type}_issues'] = ', '.join(assessment['issues'])
        
        df = pd.DataFrame([flat_entry])
        
        if os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, mode='w', header=True, index=False)
        
        return log_entry

def test_condition_monitor():
    """Test the condition monitoring system"""
    monitor = ConditionMonitor()
    
    # Test with the same image used for basic detection
    test_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
    
    if os.path.exists(test_image_path):
        print("🧪 Testing PPE condition monitoring...")
        frame = cv2.imread(test_image_path)
        
        if frame is not None:
            # Detect PPE items
            detections = monitor.detector.detect_ppe(frame)
            
            # Assess conditions
            condition_results = monitor.assess_all_ppe_conditions(frame, detections)
            
            print(f"✅ Assessed conditions for {len(condition_results)} PPE items")
            
            for ppe_type, assessment in condition_results.items():
                print(f"  {ppe_type.upper()}: {assessment['condition']} ({assessment['score']:.1f}%)")
                if assessment['issues']:
                    print(f"    Issues: {', '.join(assessment['issues'])}")
            
            # Draw condition indicators
            annotated_frame = monitor.draw_condition_indicators(frame, detections, condition_results)
            
            # Save result
            output_path = OUTPUT_DIR / "condition_assessment.jpg"
            cv2.imwrite(str(output_path), annotated_frame)
            print(f"💾 Saved condition assessment to {output_path}")
            
            # Log results
            monitor.log_condition_assessment(condition_results, str(test_image_path))
            print("📝 Logged condition assessment to CSV")
        else:
            print("❌ Could not load test image")
    else:
        print("❌ Test image not found")

if __name__ == "__main__":
    test_condition_monitor()
