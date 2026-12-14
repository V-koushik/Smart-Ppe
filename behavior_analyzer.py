"""
Behavior & Context Awareness - Pose Estimation and Safety Behavior Analysis
"""
import cv2
import numpy as np
import mediapipe as mp
from ppe_detector import PPEDetector
from config import *
import os
from datetime import datetime
import pandas as pd
import math

class BehaviorAnalyzer:
    def __init__(self):
        """
        Initialize behavior analysis system with pose estimation
        """
        self.detector = PPEDetector()
        
        # Initialize MediaPipe pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Behavior analysis parameters
        self.behavior_thresholds = {
            'helmet_angle_tolerance': 30,  # degrees
            'mask_coverage_threshold': 0.7,  # percentage
            'glove_removal_time': 5,  # seconds
            'unsafe_posture_angle': 45  # degrees
        }
        
        # Context zones (can be configured based on camera setup)
        self.safety_zones = {
            'high_risk': [(0, 0, 200, 200)],  # Example coordinates
            'chemical_area': [(400, 0, 600, 200)],
            'machinery_area': [(200, 200, 400, 400)]
        }
        
        # Behavior tracking
        self.behavior_history = {}
        self.violation_timers = {}
    
    def detect_pose(self, frame):
        """
        Detect human pose using MediaPipe
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        if results.pose_landmarks:
            return results.pose_landmarks.landmark
        return None
    
    def analyze_helmet_wearing_behavior(self, frame, pose_landmarks, helmet_detections):
        """
        Analyze if helmet is worn correctly based on pose
        """
        violations = []
        
        if not pose_landmarks or not helmet_detections:
            return violations
        
        # Get head landmarks
        nose = pose_landmarks[self.mp_pose.PoseLandmark.NOSE]
        left_ear = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_EAR]
        right_ear = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR]
        
        # Calculate head angle
        head_angle = self.calculate_angle(
            (left_ear.x, left_ear.y),
            (nose.x, nose.y),
            (right_ear.x, right_ear.y)
        )
        
        # Check if helmet is properly positioned
        for helmet in helmet_detections:
            helmet_center = self.get_bbox_center(helmet['bbox'])
            head_center = (nose.x * frame.shape[1], nose.y * frame.shape[0])
            
            # Check if helmet is aligned with head
            distance = math.sqrt(
                (helmet_center[0] - head_center[0])**2 + 
                (helmet_center[1] - head_center[1])**2
            )
            
            if distance > 50:  # Helmet not properly aligned
                violations.append('helmet_misaligned')
            
            # Check head angle for proper helmet wearing
            if abs(head_angle) > self.behavior_thresholds['helmet_angle_tolerance']:
                violations.append('helmet_angle_incorrect')
        
        return violations
    
    def analyze_mask_wearing_behavior(self, frame, pose_landmarks, mask_detections):
        """
        Analyze if mask is worn correctly
        """
        violations = []
        
        if not pose_landmarks or not mask_detections:
            return violations
        
        # Get facial landmarks
        nose = pose_landmarks[self.mp_pose.PoseLandmark.NOSE]
        mouth_left = pose_landmarks[self.mp_pose.PoseLandmark.MOUTH_LEFT]
        mouth_right = pose_landmarks[self.mp_pose.PoseLandmark.MOUTH_RIGHT]
        
        # Check mask coverage
        for mask in mask_detections:
            mask_bbox = mask['bbox']
            nose_pos = (nose.x * frame.shape[1], nose.y * frame.shape[0])
            
            # Check if nose is covered by mask
            if not self.is_point_in_bbox(nose_pos, mask_bbox):
                violations.append('mask_nose_exposed')
            
            # Check if mouth area is covered
            mouth_center = (
                (mouth_left.x + mouth_right.x) / 2 * frame.shape[1],
                (mouth_left.y + mouth_right.y) / 2 * frame.shape[0]
            )
            
            if not self.is_point_in_bbox(mouth_center, mask_bbox):
                violations.append('mask_mouth_exposed')
        
        return violations
    
    def analyze_glove_behavior(self, frame, pose_landmarks, glove_detections):
        """
        Analyze glove wearing behavior and removal patterns
        """
        violations = []
        
        if not pose_landmarks:
            return violations
        
        # Get hand landmarks
        left_wrist = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
        left_hand = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_PINKY]
        right_hand = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_PINKY]
        
        # Check if hands are in high-risk areas without gloves
        current_time = datetime.now()
        
        for hand_landmark, hand_name in [(left_hand, 'left'), (right_hand, 'right')]:
            hand_pos = (hand_landmark.x * frame.shape[1], hand_landmark.y * frame.shape[0])
            
            # Check if hand is in high-risk zone
            if self.is_in_high_risk_zone(hand_pos):
                # Check if glove is detected near this hand
                has_glove = False
                for glove in glove_detections:
                    glove_center = self.get_bbox_center(glove['bbox'])
                    distance = math.sqrt(
                        (hand_pos[0] - glove_center[0])**2 + 
                        (hand_pos[1] - glove_center[1])**2
                    )
                    if distance < 50:
                        has_glove = True
                        break
                
                if not has_glove:
                    # Track violation time
                    violation_key = f"{hand_name}_hand_no_glove"
                    if violation_key not in self.violation_timers:
                        self.violation_timers[violation_key] = current_time
                    else:
                        violation_duration = (current_time - self.violation_timers[violation_key]).seconds
                        if violation_duration > self.behavior_thresholds['glove_removal_time']:
                            violations.append(f'{hand_name}_hand_no_glove_extended')
                else:
                    # Reset timer if glove is present
                    if f"{hand_name}_hand_no_glove" in self.violation_timers:
                        del self.violation_timers[f"{hand_name}_hand_no_glove"]
        
        return violations
    
    def analyze_posture_safety(self, frame, pose_landmarks):
        """
        Analyze worker posture for safety violations
        """
        violations = []
        
        if not pose_landmarks:
            return violations
        
        # Get key body landmarks
        left_shoulder = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_hip = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
        left_knee = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
        right_knee = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
        
        # Analyze back posture
        shoulder_center = (
            (left_shoulder.x + right_shoulder.x) / 2,
            (left_shoulder.y + right_shoulder.y) / 2
        )
        hip_center = (
            (left_hip.x + right_hip.x) / 2,
            (left_hip.y + right_hip.y) / 2
        )
        
        # Calculate back angle
        back_angle = self.calculate_angle(
            shoulder_center,
            hip_center,
            (hip_center[0], hip_center[1] + 0.1)  # Vertical reference
        )
        
        if abs(back_angle) > self.behavior_thresholds['unsafe_posture_angle']:
            violations.append('unsafe_back_posture')
        
        # Analyze knee bending for lifting safety
        left_knee_angle = self.calculate_angle(
            (left_hip.x, left_hip.y),
            (left_knee.x, left_knee.y),
            (left_knee.x, left_knee.y + 0.1)
        )
        
        right_knee_angle = self.calculate_angle(
            (right_hip.x, right_hip.y),
            (right_knee.x, right_knee.y),
            (right_knee.x, right_knee.y + 0.1)
        )
        
        # Check for proper lifting posture (knees should be bent)
        if left_knee_angle > 160 and right_knee_angle > 160:
            violations.append('improper_lifting_posture')
        
        return violations
    
    def analyze_context_awareness(self, frame, pose_landmarks, detections):
        """
        Analyze context-aware safety behaviors
        """
        violations = []
        
        if not pose_landmarks:
            return violations
        
        # Get person center
        nose = pose_landmarks[self.mp_pose.PoseLandmark.NOSE]
        person_center = (nose.x * frame.shape[1], nose.y * frame.shape[0])
        
        # Check if person is in high-risk zones
        current_zone = self.get_current_zone(person_center)
        
        if current_zone == 'high_risk':
            # In high-risk zone, check for additional safety requirements
            has_helmet = any(det['class'] == 'Hardhat' for det in detections)
            has_vest = any(det['class'] == 'Safety Vest' for det in detections)
            
            if not has_helmet:
                violations.append('no_helmet_in_high_risk_zone')
            if not has_vest:
                violations.append('no_vest_in_high_risk_zone')
        
        elif current_zone == 'chemical_area':
            # In chemical area, mask is mandatory
            has_mask = any(det['class'] == 'Mask' for det in detections)
            if not has_mask:
                violations.append('no_mask_in_chemical_area')
        
        elif current_zone == 'machinery_area':
            # In machinery area, check for loose clothing or jewelry
            # This would require additional computer vision analysis
            violations.append('machinery_area_safety_check_needed')
        
        return violations
    
    def calculate_angle(self, point1, point2, point3):
        """
        Calculate angle between three points
        """
        # Convert to numpy arrays
        p1 = np.array(point1)
        p2 = np.array(point2)
        p3 = np.array(point3)
        
        # Calculate vectors
        v1 = p1 - p2
        v2 = p3 - p2
        
        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        return np.degrees(angle)
    
    def get_bbox_center(self, bbox):
        """Get center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def is_point_in_bbox(self, point, bbox):
        """Check if point is inside bounding box"""
        x, y = point
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def is_in_high_risk_zone(self, point):
        """Check if point is in high-risk zone"""
        x, y = point
        for zone_bbox in self.safety_zones['high_risk']:
            if self.is_point_in_bbox((x, y), zone_bbox):
                return True
        return False
    
    def get_current_zone(self, point):
        """Get current safety zone for a point"""
        x, y = point
        for zone_name, zone_bboxes in self.safety_zones.items():
            for bbox in zone_bboxes:
                if self.is_point_in_bbox((x, y), bbox):
                    return zone_name
        return 'safe'
    
    def analyze_all_behaviors(self, frame, detections):
        """
        Perform comprehensive behavior analysis
        """
        # Detect pose
        pose_landmarks = self.detect_pose(frame)
        
        if not pose_landmarks:
            return {
                'pose_detected': False,
                'violations': [],
                'behavior_score': 0
            }
        
        # Separate detections by type
        helmet_detections = [d for d in detections if d['class'] == 'Hardhat']
        mask_detections = [d for d in detections if d['class'] == 'Mask']
        glove_detections = [d for d in detections if d['class'] == 'Gloves']  # If available
        
        all_violations = []
        
        # Analyze different behaviors
        helmet_violations = self.analyze_helmet_wearing_behavior(frame, pose_landmarks, helmet_detections)
        mask_violations = self.analyze_mask_wearing_behavior(frame, pose_landmarks, mask_detections)
        glove_violations = self.analyze_glove_behavior(frame, pose_landmarks, glove_detections)
        posture_violations = self.analyze_posture_safety(frame, pose_landmarks)
        context_violations = self.analyze_context_awareness(frame, pose_landmarks, detections)
        
        all_violations.extend(helmet_violations)
        all_violations.extend(mask_violations)
        all_violations.extend(glove_violations)
        all_violations.extend(posture_violations)
        all_violations.extend(context_violations)
        
        # Calculate behavior score
        total_checks = 10  # Total number of behavior checks
        violation_count = len(all_violations)
        behavior_score = max(0, (total_checks - violation_count) / total_checks * 100)
        
        return {
            'pose_detected': True,
            'violations': all_violations,
            'behavior_score': behavior_score,
            'helmet_violations': helmet_violations,
            'mask_violations': mask_violations,
            'glove_violations': glove_violations,
            'posture_violations': posture_violations,
            'context_violations': context_violations
        }
    
    def draw_pose_and_behavior(self, frame, pose_landmarks, behavior_results):
        """
        Draw pose landmarks and behavior analysis results
        """
        annotated_frame = frame.copy()
        
        # Draw pose landmarks
        if pose_landmarks:
            # Draw key landmarks manually
            for landmark in pose_landmarks:
                x = int(landmark.x * annotated_frame.shape[1])
                y = int(landmark.y * annotated_frame.shape[0])
                cv2.circle(annotated_frame, (x, y), 3, (0, 255, 0), -1)
        
        # Draw behavior analysis results
        y_offset = 100
        cv2.putText(annotated_frame, f"Behavior Score: {behavior_results['behavior_score']:.1f}%", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if behavior_results['violations']:
            cv2.putText(annotated_frame, "SAFETY VIOLATIONS:", 
                       (10, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            for i, violation in enumerate(behavior_results['violations'][:5]):  # Show first 5 violations
                cv2.putText(annotated_frame, f"- {violation}", 
                           (10, y_offset + 60 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        else:
            cv2.putText(annotated_frame, "SAFE BEHAVIOR DETECTED", 
                       (10, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return annotated_frame
    
    def log_behavior_analysis(self, behavior_results, frame_path=None):
        """
        Log behavior analysis results
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'frame_path': frame_path or 'realtime',
            'pose_detected': behavior_results['pose_detected'],
            'behavior_score': behavior_results['behavior_score'],
            'total_violations': len(behavior_results['violations']),
            'violations': ', '.join(behavior_results['violations']),
            'helmet_violations': ', '.join(behavior_results['helmet_violations']),
            'mask_violations': ', '.join(behavior_results['mask_violations']),
            'glove_violations': ', '.join(behavior_results['glove_violations']),
            'posture_violations': ', '.join(behavior_results['posture_violations']),
            'context_violations': ', '.join(behavior_results['context_violations'])
        }
        
        # Save to CSV
        csv_path = LOGS_DIR / "behavior_analysis.csv"
        df = pd.DataFrame([log_entry])
        
        if os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, mode='w', header=True, index=False)
        
        return log_entry

def test_behavior_analyzer():
    """Test the behavior analysis system"""
    analyzer = BehaviorAnalyzer()
    
    # Test with the same image used for basic detection
    test_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
    
    if os.path.exists(test_image_path):
        print("🧪 Testing behavior analysis...")
        frame = cv2.imread(test_image_path)
        
        if frame is not None:
            # Detect PPE items
            detections = analyzer.detector.detect_ppe(frame)
            
            # Analyze behaviors
            behavior_results = analyzer.analyze_all_behaviors(frame, detections)
            
            print(f"✅ Behavior analysis completed")
            print(f"   Pose detected: {behavior_results['pose_detected']}")
            print(f"   Behavior score: {behavior_results['behavior_score']:.1f}%")
            print(f"   Total violations: {len(behavior_results['violations'])}")
            
            if behavior_results['violations']:
                print("   Violations found:")
                for violation in behavior_results['violations']:
                    print(f"     - {violation}")
            
            # Draw pose and behavior indicators
            pose_landmarks = analyzer.detect_pose(frame)
            annotated_frame = analyzer.draw_pose_and_behavior(frame, pose_landmarks, behavior_results)
            
            # Save result
            output_path = OUTPUT_DIR / "behavior_analysis.jpg"
            cv2.imwrite(str(output_path), annotated_frame)
            print(f"💾 Saved behavior analysis to {output_path}")
            
            # Log results
            analyzer.log_behavior_analysis(behavior_results, str(test_image_path))
            print("📝 Logged behavior analysis to CSV")
        else:
            print("❌ Could not load test image")
    else:
        print("❌ Test image not found")

if __name__ == "__main__":
    test_behavior_analyzer()
