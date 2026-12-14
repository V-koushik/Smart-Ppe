"""
Real-time PPE Compliance Monitoring
"""
import cv2
import time
import threading
from datetime import datetime
import numpy as np
from ppe_detector import PPEDetector
from config import *

class RealTimeProcessor:
    def __init__(self, camera_id=0, worker_role="general_worker"):
        """
        Initialize real-time PPE monitoring
        """
        self.camera_id = camera_id
        self.worker_role = worker_role
        self.detector = PPEDetector()
        self.cap = None
        self.running = False
        self.frame_count = 0
        self.start_time = None
        
        # Performance metrics
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Alert system
        self.last_alert_time = 0
        self.alert_cooldown = ALERT_SETTINGS['alert_cooldown']
        
    def initialize_camera(self):
        """Initialize camera capture"""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                print(f"❌ Could not open camera {self.camera_id}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_SETTINGS['width'])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_SETTINGS['height'])
            self.cap.set(cv2.CAP_PROP_FPS, VIDEO_SETTINGS['fps'])
            
            print(f"✅ Camera {self.camera_id} initialized successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error initializing camera: {e}")
            return False
    
    def calculate_fps(self):
        """Calculate current FPS"""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:  # Update every second
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def trigger_alert(self, compliance_result):
        """Trigger alert for non-compliance"""
        current_time = time.time()
        
        if (current_time - self.last_alert_time) >= self.alert_cooldown:
            if not compliance_result['compliant']:
                print(f"🚨 ALERT: PPE Violation detected!")
                print(f"   Missing: {compliance_result['missing_items']}")
                print(f"   Violations: {compliance_result['violations']}")
                
                # Sound alert (if enabled)
                if ALERT_SETTINGS['sound_alerts']:
                    print("\a")  # System beep
                
                self.last_alert_time = current_time
    
    def process_frame(self, frame):
        """Process a single frame for PPE detection"""
        # Detect PPE items
        detections = self.detector.detect_ppe(frame)
        
        # Check compliance
        compliance_result = self.detector.check_compliance(detections, self.worker_role)
        
        # Draw detections and compliance status
        annotated_frame = self.detector.draw_detections(frame, detections, compliance_result)
        
        # Add FPS counter
        fps_text = f"FPS: {self.current_fps:.1f}"
        cv2.putText(annotated_frame, fps_text, (annotated_frame.shape[1] - 100, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add frame counter
        frame_text = f"Frame: {self.frame_count}"
        cv2.putText(annotated_frame, frame_text, (annotated_frame.shape[1] - 100, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated_frame, timestamp, (10, annotated_frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Log detection (every few frames to avoid spam)
        if self.frame_count % 30 == 0:  # Log every 30 frames
            self.detector.log_detection(detections, compliance_result)
        
        # Trigger alerts
        self.trigger_alert(compliance_result)
        
        return annotated_frame, detections, compliance_result
    
    def run(self):
        """Main processing loop"""
        if not self.initialize_camera():
            return
        
        self.running = True
        self.start_time = time.time()
        
        print("🎥 Starting real-time PPE monitoring...")
        print("Press 'q' to quit, 's' to save current frame, 'r' to change role")
        print(f"Worker role: {self.worker_role}")
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to read frame from camera")
                    break
                
                self.frame_count += 1
                
                # Process frame
                annotated_frame, detections, compliance_result = self.process_frame(frame)
                
                # Calculate FPS
                self.calculate_fps()
                
                # Display frame
                cv2.imshow('Smart PPE Compliance Checker', annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = OUTPUT_DIR / f"capture_{timestamp}.jpg"
                    cv2.imwrite(str(filename), annotated_frame)
                    print(f"💾 Frame saved to {filename}")
                elif key == ord('r'):
                    # Change worker role
                    self.change_worker_role()
                
        except KeyboardInterrupt:
            print("\n⏹️ Stopping monitoring...")
        except Exception as e:
            print(f"❌ Error in processing loop: {e}")
        finally:
            self.cleanup()
    
    def change_worker_role(self):
        """Change worker role interactively"""
        print("\n👷 Available worker roles:")
        for i, role in enumerate(COMPLIANCE_RULES.keys()):
            print(f"  {i+1}. {role}")
        
        try:
            choice = input("Enter role number (or press Enter to skip): ").strip()
            if choice:
                role_index = int(choice) - 1
                roles = list(COMPLIANCE_RULES.keys())
                if 0 <= role_index < len(roles):
                    self.worker_role = roles[role_index]
                    print(f"✅ Worker role changed to: {self.worker_role}")
                else:
                    print("❌ Invalid role number")
        except ValueError:
            print("❌ Invalid input")
    
    def cleanup(self):
        """Clean up resources"""
        self.running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        if self.start_time:
            total_time = time.time() - self.start_time
            avg_fps = self.frame_count / total_time if total_time > 0 else 0
            print(f"\n📊 Session Summary:")
            print(f"   Total frames processed: {self.frame_count}")
            print(f"   Total time: {total_time:.1f} seconds")
            print(f"   Average FPS: {avg_fps:.1f}")
            print(f"   Log file: {LOG_SETTINGS['csv_file']}")

def main():
    """Main function to run real-time monitoring"""
    print("🛡️ Smart PPE Compliance Checker - Real-time Mode")
    print("=" * 50)
    
    # Get camera ID
    camera_id = 0
    try:
        camera_input = input("Enter camera ID (default: 0): ").strip()
        if camera_input:
            camera_id = int(camera_input)
    except ValueError:
        print("Using default camera ID: 0")
    
    # Get worker role
    worker_role = "general_worker"
    try:
        role_input = input("Enter worker role (default: general_worker): ").strip()
        if role_input and role_input in COMPLIANCE_RULES:
            worker_role = role_input
    except:
        pass
    
    # Start monitoring
    processor = RealTimeProcessor(camera_id=camera_id, worker_role=worker_role)
    processor.run()

if __name__ == "__main__":
    main()
