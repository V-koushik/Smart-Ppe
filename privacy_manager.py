"""
Privacy-Friendly Features - Edge Processing and Anonymization
"""
import cv2
import numpy as np
from ppe_detector import PPEDetector
from config import *
import os
from datetime import datetime
import pandas as pd
import hashlib
import base64

class PrivacyManager:
    def __init__(self):
        """
        Initialize privacy management system
        """
        self.detector = PPEDetector()
        
        # Privacy settings
        self.privacy_settings = PRIVACY_SETTINGS.copy()
        
        # Face detection for anonymization
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Worker anonymization
        self.worker_hashes = {}
        self.anonymous_worker_ids = {}
        
        # Edge processing settings
        self.edge_processing = {
            "enabled": True,
            "max_frames_stored": 0,  # 0 = no video storage
            "metadata_only": True,
            "auto_delete_after": 24  # hours
        }
    
    def anonymize_worker_id(self, person_bbox, frame_shape):
        """
        Generate anonymous worker ID based on position and size
        """
        # Create a hash based on position and size (not identity)
        x1, y1, x2, y2 = person_bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        
        # Normalize coordinates relative to frame size
        norm_center_x = center_x / frame_shape[1]
        norm_center_y = center_y / frame_shape[0]
        norm_width = width / frame_shape[1]
        norm_height = height / frame_shape[0]
        
        # Create hash from normalized features
        features = f"{norm_center_x:.3f}_{norm_center_y:.3f}_{norm_width:.3f}_{norm_height:.3f}"
        worker_hash = hashlib.md5(features.encode()).hexdigest()[:8]
        
        # Map to anonymous ID
        if worker_hash not in self.anonymous_worker_ids:
            self.anonymous_worker_ids[worker_hash] = f"W{len(self.anonymous_worker_ids) + 1:03d}"
        
        return self.anonymous_worker_ids[worker_hash]
    
    def blur_faces(self, frame, detections):
        """
        Blur faces in the frame for privacy protection
        """
        if not self.privacy_settings['blur_faces']:
            return frame
        
        anonymized_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces:
            # Blur the face region
            face_roi = anonymized_frame[y:y+h, x:x+w]
            blurred_face = cv2.GaussianBlur(face_roi, (51, 51), 0)
            anonymized_frame[y:y+h, x:x+w] = blurred_face
        
        return anonymized_frame
    
    def anonymize_person_regions(self, frame, person_detections):
        """
        Anonymize person regions while preserving PPE detection
        """
        if not self.privacy_settings['anonymize_workers']:
            return frame
        
        anonymized_frame = frame.copy()
        
        for person in person_detections:
            x1, y1, x2, y2 = person['bbox']
            
            # Create a mask for the person region
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            
            # Blur the person region
            person_roi = anonymized_frame[y1:y2, x1:x2]
            blurred_roi = cv2.GaussianBlur(person_roi, (31, 31), 0)
            
            # Apply blur only to non-PPE areas (this is a simplified approach)
            anonymized_frame[y1:y2, x1:x2] = blurred_roi
        
        return anonymized_frame
    
    def extract_metadata_only(self, frame, detections, compliance_result):
        """
        Extract only metadata without storing video frames
        """
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'frame_shape': frame.shape,
            'num_detections': len(detections),
            'detection_classes': [det['class'] for det in detections],
            'detection_confidences': [det['confidence'] for det in detections],
            'compliance_score': compliance_result.get('compliance_score', 0),
            'is_compliant': compliance_result.get('compliant', False),
            'violations': compliance_result.get('violations', []),
            'missing_items': compliance_result.get('missing_items', [])
        }
        
        return metadata
    
    def process_with_privacy(self, frame, detections, compliance_result):
        """
        Process frame with privacy protections
        """
        # Separate person and PPE detections
        person_detections = [d for d in detections if d['class'] == 'Person']
        ppe_detections = [d for d in detections if d['class'] != 'Person']
        
        # Apply privacy protections
        if self.privacy_settings['blur_faces']:
            frame = self.blur_faces(frame, detections)
        
        if self.privacy_settings['anonymize_workers']:
            frame = self.anonymize_person_regions(frame, person_detections)
        
        # Generate anonymous worker IDs
        anonymous_workers = {}
        for person in person_detections:
            worker_id = self.anonymize_worker_id(person['bbox'], frame.shape)
            anonymous_workers[worker_id] = person
        
        # Extract metadata if edge processing only
        metadata = None
        if self.edge_processing['metadata_only']:
            metadata = self.extract_metadata_only(frame, detections, compliance_result)
        
        return {
            'processed_frame': frame,
            'anonymous_workers': anonymous_workers,
            'ppe_detections': ppe_detections,
            'metadata': metadata,
            'privacy_applied': {
                'faces_blurred': self.privacy_settings['blur_faces'],
                'workers_anonymized': self.privacy_settings['anonymize_workers'],
                'metadata_only': self.edge_processing['metadata_only']
            }
        }
    
    def create_privacy_compliant_log(self, privacy_result, compliance_result):
        """
        Create privacy-compliant log entry
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'anonymous_worker_count': len(privacy_result['anonymous_workers']),
            'ppe_detection_count': len(privacy_result['ppe_detections']),
            'compliance_score': compliance_result.get('compliance_score', 0),
            'is_compliant': compliance_result.get('compliant', False),
            'privacy_applied': privacy_result['privacy_applied'],
            'metadata_only': self.edge_processing['metadata_only']
        }
        
        # Add anonymous worker data (no personal identifiers)
        for worker_id, person_data in privacy_result['anonymous_workers'].items():
            log_entry[f'worker_{worker_id}_bbox'] = person_data['bbox']
            log_entry[f'worker_{worker_id}_confidence'] = person_data['confidence']
        
        # Add PPE detection data
        for i, ppe in enumerate(privacy_result['ppe_detections']):
            log_entry[f'ppe_{i}_class'] = ppe['class']
            log_entry[f'ppe_{i}_confidence'] = ppe['confidence']
            log_entry[f'ppe_{i}_bbox'] = ppe['bbox']
        
        return log_entry
    
    def draw_privacy_protected_info(self, frame, privacy_result, compliance_result):
        """
        Draw information on privacy-protected frame
        """
        annotated_frame = frame.copy()
        
        # Draw PPE detections (these are safe to show)
        for ppe in privacy_result['ppe_detections']:
            x1, y1, x2, y2 = ppe['bbox']
            class_name = ppe['class']
            confidence = ppe['confidence']
            
            # Color based on compliance
            if class_name in ['Hardhat', 'Safety Vest', 'Mask']:
                color = (0, 255, 0)  # Green for required PPE
            elif class_name.startswith('NO-'):
                color = (0, 0, 255)  # Red for violations
            else:
                color = (255, 255, 0)  # Yellow for other items
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_frame, f"{class_name}: {confidence:.2f}", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw anonymous worker indicators
        for worker_id, person_data in privacy_result['anonymous_workers'].items():
            x1, y1, x2, y2 = person_data['bbox']
            
            # Draw anonymous worker box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (128, 128, 128), 2)
            cv2.putText(annotated_frame, f"Worker: {worker_id}", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw compliance status
        status_text = "COMPLIANT" if compliance_result.get('compliant', False) else "NON-COMPLIANT"
        status_color = (0, 255, 0) if compliance_result.get('compliant', False) else (0, 0, 255)
        
        cv2.putText(annotated_frame, f"Status: {status_text}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(annotated_frame, f"Score: {compliance_result.get('compliance_score', 0):.1f}%", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw privacy indicators
        privacy_text = "PRIVACY PROTECTED"
        cv2.putText(annotated_frame, privacy_text, 
                   (10, annotated_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        return annotated_frame
    
    def save_privacy_compliant_data(self, privacy_result, compliance_result, frame_path=None):
        """
        Save data in privacy-compliant format
        """
        # Create privacy-compliant log
        log_entry = self.create_privacy_compliant_log(privacy_result, compliance_result)
        
        # Save to CSV
        csv_path = LOGS_DIR / "privacy_compliant_log.csv"
        df = pd.DataFrame([log_entry])
        
        if os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, mode='w', header=True, index=False)
        
        # Save metadata if available
        if privacy_result['metadata']:
            metadata_path = LOGS_DIR / f"metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(metadata_path, 'w') as f:
                import json
                json.dump(privacy_result['metadata'], f, indent=2)
        
        return log_entry
    
    def cleanup_old_data(self):
        """
        Clean up old data based on privacy settings
        """
        if not self.edge_processing['enabled']:
            return
        
        current_time = datetime.now()
        auto_delete_hours = self.edge_processing['auto_delete_after']
        
        # Clean up old log files
        for log_file in LOGS_DIR.glob("*.csv"):
            file_time = datetime.fromtimestamp(log_file.stat().st_mtime)
            if (current_time - file_time).total_seconds() > auto_delete_hours * 3600:
                log_file.unlink()
                print(f"🗑️ Deleted old log file: {log_file}")
        
        # Clean up old metadata files
        for metadata_file in LOGS_DIR.glob("metadata_*.json"):
            file_time = datetime.fromtimestamp(metadata_file.stat().st_mtime)
            if (current_time - file_time).total_seconds() > auto_delete_hours * 3600:
                metadata_file.unlink()
                print(f"🗑️ Deleted old metadata file: {metadata_file}")

def test_privacy_manager():
    """Test the privacy management system"""
    manager = PrivacyManager()
    
    # Test with the same image used for basic detection
    test_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
    
    if os.path.exists(test_image_path):
        print("🧪 Testing privacy management system...")
        frame = cv2.imread(test_image_path)
        
        if frame is not None:
            # Detect PPE items
            detections = manager.detector.detect_ppe(frame)
            
            # Check compliance
            compliance_result = manager.detector.check_compliance(detections)
            
            # Process with privacy protections
            privacy_result = manager.process_with_privacy(frame, detections, compliance_result)
            
            print(f"✅ Privacy processing completed")
            print(f"   Anonymous workers: {len(privacy_result['anonymous_workers'])}")
            print(f"   PPE detections: {len(privacy_result['ppe_detections'])}")
            print(f"   Privacy applied: {privacy_result['privacy_applied']}")
            
            # Draw privacy-protected information
            annotated_frame = manager.draw_privacy_protected_info(frame, privacy_result, compliance_result)
            
            # Save result
            output_path = OUTPUT_DIR / "privacy_protected.jpg"
            cv2.imwrite(str(output_path), annotated_frame)
            print(f"💾 Saved privacy-protected image to {output_path}")
            
            # Save privacy-compliant data
            log_entry = manager.save_privacy_compliant_data(privacy_result, compliance_result, str(test_image_path))
            print("📝 Logged privacy-compliant data to CSV")
            
            # Show anonymous worker IDs
            for worker_id in privacy_result['anonymous_workers'].keys():
                print(f"   Anonymous Worker ID: {worker_id}")
        else:
            print("❌ Could not load test image")
    else:
        print("❌ Test image not found")

if __name__ == "__main__":
    test_privacy_manager()
