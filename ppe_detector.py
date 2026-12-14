"""
Smart PPE Compliance Checker - Core Detection Module
"""
import cv2
import numpy as np
from ultralytics import YOLO
import pandas as pd
from datetime import datetime
import os
from config import *

class PPEDetector:
    def __init__(self, model_path=None, confidence=MODEL_CONFIDENCE):
        """
        Initialize the PPE detector with YOLO model
        """
        self.model_path = model_path or MODEL_PATH
        self.confidence = confidence
        self.model = None
        self.load_model()
        
        # Detection history for analytics
        self.detection_history = []
        
    def load_model(self):
        """Load the trained YOLO model"""
        try:
            if os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
                print(f"✅ Model loaded successfully from {self.model_path}")
            else:
                print(f"❌ Model file not found at {self.model_path}")
                print("Using YOLOv8n as fallback...")
                self.model = YOLO('yolov8n.pt')
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = YOLO('yolov8n.pt')
    
    def detect_ppe(self, frame):
        """
        Detect PPE items in a frame
        Returns: list of detections with class, confidence, and bounding box
        """
        if self.model is None:
            return []
        
        try:
            results = self.model(frame, conf=self.confidence, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract detection info
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Get class name
                        class_name = PPE_CLASSES.get(class_id, f"Unknown_{class_id}")
                        
                        detection = {
                            'class': class_name,
                            'class_id': class_id,
                            'confidence': float(confidence),
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'timestamp': datetime.now()
                        }
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"❌ Error in detection: {e}")
            return []
    
    def check_compliance(self, detections, worker_role="general_worker"):
        """
        Check compliance based on detected PPE items
        """
        if not detections:
            return {
                'compliant': False,
                'missing_items': [],
                'violations': [],
                'score': 0
            }
        
        # Get required and forbidden items for the role
        rules = COMPLIANCE_RULES.get(worker_role, COMPLIANCE_RULES["basic"])
        required = rules["required"]
        forbidden = rules["forbidden"]
        
        # Extract detected classes
        detected_classes = [det['class'] for det in detections]
        
        # Check for missing required items
        missing_items = [item for item in required if item not in detected_classes]
        
        # Check for violations (forbidden items)
        violations = [item for item in forbidden if item in detected_classes]
        
        # Calculate compliance score
        total_required = len(required)
        found_required = total_required - len(missing_items)
        compliance_score = (found_required / total_required) * 100 if total_required > 0 else 0
        
        # Determine if compliant
        is_compliant = len(missing_items) == 0 and len(violations) == 0
        
        return {
            'compliant': is_compliant,
            'missing_items': missing_items,
            'violations': violations,
            'score': compliance_score,
            'detected_items': detected_classes
        }
    
    def draw_detections(self, frame, detections, compliance_result):
        """
        Draw bounding boxes and compliance status on frame
        """
        annotated_frame = frame.copy()
        
        # Define colors
        compliant_color = (0, 255, 0)  # Green
        non_compliant_color = (0, 0, 255)  # Red
        neutral_color = (255, 255, 0)  # Yellow
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            # Determine color based on compliance
            if class_name in COMPLIANCE_RULES["basic"]["required"]:
                color = compliant_color
            elif class_name in COMPLIANCE_RULES["basic"]["forbidden"]:
                color = non_compliant_color
            else:
                color = neutral_color
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw compliance status
        status_text = "COMPLIANT" if compliance_result['compliant'] else "NON-COMPLIANT"
        status_color = compliant_color if compliance_result['compliant'] else non_compliant_color
        
        # Status background
        cv2.rectangle(annotated_frame, (10, 10), (300, 80), (0, 0, 0), -1)
        cv2.rectangle(annotated_frame, (10, 10), (300, 80), status_color, 2)
        
        # Status text
        cv2.putText(annotated_frame, f"Status: {status_text}", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(annotated_frame, f"Score: {compliance_result['score']:.1f}%", (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Missing items
        if compliance_result['missing_items']:
            missing_text = f"Missing: {', '.join(compliance_result['missing_items'])}"
            cv2.putText(annotated_frame, missing_text, (20, 85), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, non_compliant_color, 1)
        
        return annotated_frame
    
    def log_detection(self, detections, compliance_result, frame_path=None, worker_id=None, worker_role=None):
        """
        Log detection results to CSV
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'compliant': compliance_result['compliant'],
            'score': compliance_result['score'],
            'missing_items': ', '.join(compliance_result['missing_items']),
            'violations': ', '.join(compliance_result['violations']),
            'detected_items': ', '.join(compliance_result['detected_items']),
            'num_detections': len(detections),
            'frame_path': frame_path or 'realtime',
            'worker_id': worker_id if worker_id is not None else '',
            'worker_role': worker_role if worker_role is not None else ''
        }
        
        # Add to history
        self.detection_history.append(log_entry)
        
        # Save to CSV
        df = pd.DataFrame([log_entry])
        csv_path = LOG_SETTINGS['csv_file']
        
        if os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, mode='w', header=True, index=False)
        
        return log_entry

def test_detector():
    """Test the PPE detector with a sample image"""
    detector = PPEDetector()
    
    # Test with a sample image if available
    test_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
    
    if os.path.exists(test_image_path):
        print("🧪 Testing PPE detector...")
        frame = cv2.imread(test_image_path)
        
        if frame is not None:
            detections = detector.detect_ppe(frame)
            compliance = detector.check_compliance(detections)
            
            print(f"✅ Detected {len(detections)} items")
            print(f"📊 Compliance: {compliance['compliant']} (Score: {compliance['score']:.1f}%)")
            
            if detections:
                print("🔍 Detected items:")
                for det in detections:
                    print(f"  - {det['class']}: {det['confidence']:.2f}")
            
            # Draw and save result
            annotated_frame = detector.draw_detections(frame, detections, compliance)
            output_path = OUTPUT_DIR / "test_detection.jpg"
            cv2.imwrite(str(output_path), annotated_frame)
            print(f"💾 Saved annotated image to {output_path}")
            
            # Log the detection
            detector.log_detection(detections, compliance, str(test_image_path))
            print("📝 Logged detection to CSV")
        else:
            print("❌ Could not load test image")
    else:
        print("❌ Test image not found")

if __name__ == "__main__":
    test_detector()
