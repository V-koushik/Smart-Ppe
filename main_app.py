"""
Smart PPE Compliance Checker - Main Application
Comprehensive integration of all features
"""
import cv2
import numpy as np
import time
import threading
from datetime import datetime
import argparse
import sys
import os
from pathlib import Path

# Import all our modules
from ppe_detector import PPEDetector
from condition_monitor import ConditionMonitor
from behavior_analyzer import BehaviorAnalyzer
from role_manager import RoleManager
from privacy_manager import PrivacyManager
from analytics_engine import AnalyticsEngine
from emergency_system import EmergencySystem
from gamification_system import GamificationSystem
from config import *

class SmartPPEComplianceSystem:
    def __init__(self, camera_id=0, enable_all_features=True):
        """
        Initialize the comprehensive PPE compliance system
        """
        print("🛡️ Initializing Smart PPE Compliance Checker...")
        
        # Core components
        self.detector = PPEDetector()
        self.camera_id = camera_id
        self.cap = None
        self.running = False
        
        # Advanced features
        self.enable_all_features = enable_all_features
        
        if enable_all_features:
            self.condition_monitor = ConditionMonitor()
            self.behavior_analyzer = BehaviorAnalyzer()
            self.role_manager = RoleManager()
            self.privacy_manager = PrivacyManager()
            self.analytics_engine = AnalyticsEngine()
            self.emergency_system = EmergencySystem()
            self.gamification_system = GamificationSystem()
            print("✅ All advanced features enabled")
        else:
            print("⚠️ Running in basic mode - advanced features disabled")
        
        # System state
        self.frame_count = 0
        self.start_time = None
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Performance metrics
        self.processing_times = {
            'detection': [],
            'condition': [],
            'behavior': [],
            'role': [],
            'privacy': [],
            'emergency': [],
            'gamification': []
        }
    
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
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def process_frame_comprehensive(self, frame):
        """
        Process frame with all available features
        """
        start_time = time.time()
        results = {}
        
        # 1. Basic PPE Detection
        detection_start = time.time()
        detections = self.detector.detect_ppe(frame)
        compliance_result = self.detector.check_compliance(detections)
        results['detection'] = {'detections': detections, 'compliance': compliance_result}
        self.processing_times['detection'].append(time.time() - detection_start)
        
        if not self.enable_all_features:
            return results, frame
        
        # 2. PPE Condition Monitoring
        condition_start = time.time()
        condition_results = self.condition_monitor.assess_all_ppe_conditions(frame, detections)
        results['condition'] = condition_results
        self.processing_times['condition'].append(time.time() - condition_start)
        
        # 3. Behavior Analysis
        behavior_start = time.time()
        behavior_results = self.behavior_analyzer.analyze_all_behaviors(frame, detections)
        results['behavior'] = behavior_results
        self.processing_times['behavior'].append(time.time() - behavior_start)
        
        # 4. Role Management
        role_start = time.time()
        person_detections = [d for d in detections if d['class'] == 'Person']
        role_results = {}
        if person_detections:
            # Use first person for role analysis
            person = person_detections[0]
            worker_id = "worker_001"  # This could be determined from face recognition or RFID
            role_results = self.role_manager.check_comprehensive_compliance(
                worker_id, person['bbox'], detections
            )
        results['role'] = role_results
        self.processing_times['role'].append(time.time() - role_start)
        
        # 5. Privacy Management
        privacy_start = time.time()
        privacy_results = self.privacy_manager.process_with_privacy(frame, detections, compliance_result)
        results['privacy'] = privacy_results
        self.processing_times['privacy'].append(time.time() - privacy_start)
        
        # 6. Emergency System
        emergency_start = time.time()
        emergency_results = self.emergency_system.process_emergency_check(
            frame, detections, compliance_result, behavior_results, role_results
        )
        results['emergency'] = emergency_results
        self.processing_times['emergency'].append(time.time() - emergency_start)
        
        # 7. Gamification
        gamification_start = time.time()
        if person_detections and role_results:
            worker_id = role_results.get('worker_id', 'worker_001')
            role = role_results.get('role', 'general_worker')
            points = self.gamification_system.calculate_points(compliance_result, worker_id, role)
            worker_record, new_badges = self.gamification_system.update_worker_stats(
                worker_id, points, compliance_result, role
            )
            results['gamification'] = {
                'points': points,
                'worker_record': worker_record,
                'new_badges': new_badges
            }
        self.processing_times['gamification'].append(time.time() - gamification_start)
        
        return results, privacy_results['processed_frame']
    
    def draw_comprehensive_info(self, frame, results):
        """
        Draw comprehensive information on frame
        """
        annotated_frame = frame.copy()
        
        # Basic compliance info
        if 'detection' in results:
            compliance = results['detection']['compliance']
            status_text = "COMPLIANT" if compliance['compliant'] else "NON-COMPLIANT"
            status_color = (0, 255, 0) if compliance['compliant'] else (0, 0, 255)
            
            cv2.putText(annotated_frame, f"Status: {status_text}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(annotated_frame, f"Score: {compliance['score']:.1f}%", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Role information
        if 'role' in results and results['role']:
            role_info = results['role']
            cv2.putText(annotated_frame, f"Role: {role_info.get('role', 'Unknown')}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f"Zone: {role_info.get('zone_compliance', {}).get('current_zone', 'Unknown')}", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Behavior information
        if 'behavior' in results and results['behavior']['pose_detected']:
            behavior_score = results['behavior']['behavior_score']
            cv2.putText(annotated_frame, f"Behavior: {behavior_score:.1f}%", 
                       (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Emergency information
        if 'emergency' in results:
            emergency_level = results['emergency']['emergency_assessment']['level']
            if emergency_level != 'none':
                emergency_color = (0, 0, 255) if emergency_level in ['critical', 'high'] else (0, 165, 255)
                cv2.putText(annotated_frame, f"EMERGENCY: {emergency_level.upper()}", 
                           (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, emergency_color, 2)
        
        # Gamification information
        if 'gamification' in results:
            points = results['gamification']['points']
            cv2.putText(annotated_frame, f"Points: {points}", 
                       (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
            if results['gamification']['new_badges']:
                cv2.putText(annotated_frame, f"NEW BADGE: {', '.join(results['gamification']['new_badges'])}", 
                           (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # System information
        cv2.putText(annotated_frame, f"FPS: {self.current_fps:.1f}", 
                   (annotated_frame.shape[1] - 100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Frame: {self.frame_count}", 
                   (annotated_frame.shape[1] - 100, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated_frame, timestamp, 
                   (10, annotated_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return annotated_frame
    
    def run_analytics_periodically(self):
        """
        Run analytics periodically in background
        """
        while self.running:
            time.sleep(300)  # Run every 5 minutes
            if self.enable_all_features:
                try:
                    print("📊 Running periodic analytics...")
                    report = self.analytics_engine.create_analytics_report()
                    report_path = self.analytics_engine.save_analytics_report(report)
                    print(f"📈 Analytics report saved: {report_path}")
                except Exception as e:
                    print(f"❌ Analytics error: {e}")
    
    def run(self):
        """
        Main processing loop
        """
        if not self.initialize_camera():
            return
        
        self.running = True
        self.start_time = time.time()
        
        # Start analytics thread
        if self.enable_all_features:
            analytics_thread = threading.Thread(target=self.run_analytics_periodically)
            analytics_thread.daemon = True
            analytics_thread.start()
        
        print("🎥 Starting comprehensive PPE monitoring...")
        print("Press 'q' to quit, 's' to save frame, 'a' to run analytics, 'g' to show gamification")
        print("Press '1' for basic mode, '2' for advanced mode")
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to read frame from camera")
                    break
                
                self.frame_count += 1
                
                # Process frame
                results, processed_frame = self.process_frame_comprehensive(frame)
                
                # Draw information
                annotated_frame = self.draw_comprehensive_info(processed_frame, results)
                
                # Calculate FPS
                self.calculate_fps()
                
                # Display frame
                cv2.imshow('Smart PPE Compliance Checker - Comprehensive', annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = OUTPUT_DIR / f"comprehensive_capture_{timestamp}.jpg"
                    cv2.imwrite(str(filename), annotated_frame)
                    print(f"💾 Frame saved to {filename}")
                elif key == ord('a') and self.enable_all_features:
                    # Run analytics
                    print("📊 Running analytics...")
                    report = self.analytics_engine.create_analytics_report()
                    report_path = self.analytics_engine.save_analytics_report(report)
                    print(f"📈 Analytics report saved: {report_path}")
                elif key == ord('g') and self.enable_all_features:
                    # Show gamification dashboard
                    print("🏆 Gamification Dashboard:")
                    leaderboard = self.gamification_system.generate_leaderboard('daily')
                    if not leaderboard.empty:
                        print("Daily Leaderboard:")
                        for idx, row in leaderboard.head(5).iterrows():
                            print(f"  {idx+1}. {row['worker_id']}: {row['daily_points']} points")
                elif key == ord('1'):
                    # Switch to basic mode
                    self.enable_all_features = False
                    print("⚠️ Switched to basic mode")
                elif key == ord('2'):
                    # Switch to advanced mode
                    self.enable_all_features = True
                    print("✅ Switched to advanced mode")
                
        except KeyboardInterrupt:
            print("\n⏹️ Stopping monitoring...")
        except Exception as e:
            print(f"❌ Error in processing loop: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # Print performance summary
        if self.start_time:
            total_time = time.time() - self.start_time
            avg_fps = self.frame_count / total_time if total_time > 0 else 0
            
            print(f"\n📊 Performance Summary:")
            print(f"   Total frames processed: {self.frame_count}")
            print(f"   Total time: {total_time:.1f} seconds")
            print(f"   Average FPS: {avg_fps:.1f}")
            
            if self.enable_all_features:
                print(f"\n⏱️ Processing Times (average):")
                for feature, times in self.processing_times.items():
                    if times:
                        avg_time = sum(times) / len(times) * 1000  # Convert to ms
                        print(f"   {feature}: {avg_time:.1f}ms")
        
        # Save final data
        if self.enable_all_features:
            try:
                # Save gamification data
                self.gamification_system.save_gamification_data()
                print("💾 Gamification data saved")
                
                # Clean up privacy data
                self.privacy_manager.cleanup_old_data()
                print("🗑️ Old privacy data cleaned up")
                
            except Exception as e:
                print(f"❌ Error during cleanup: {e}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Smart PPE Compliance Checker')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID (default: 0)')
    parser.add_argument('--basic', action='store_true', help='Run in basic mode only')
    parser.add_argument('--test', action='store_true', help='Run test mode with sample image')
    
    args = parser.parse_args()
    
    if args.test:
        # Test mode with sample image
        print("🧪 Running in test mode...")
        test_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
        
        if os.path.exists(test_image_path):
            system = SmartPPEComplianceSystem(camera_id=args.camera, enable_all_features=not args.basic)
            frame = cv2.imread(test_image_path)
            
            if frame is not None:
                results, processed_frame = system.process_frame_comprehensive(frame)
                annotated_frame = system.draw_comprehensive_info(processed_frame, results)
                
                # Save result
                output_path = OUTPUT_DIR / "comprehensive_test_result.jpg"
                cv2.imwrite(str(output_path), annotated_frame)
                print(f"💾 Test result saved to {output_path}")
                
                # Print results summary
                print(f"\n📊 Test Results Summary:")
                if 'detection' in results:
                    compliance = results['detection']['compliance']
                    print(f"   Compliance: {compliance['compliant']} (Score: {compliance['score']:.1f}%)")
                
                if 'emergency' in results:
                    emergency_level = results['emergency']['emergency_assessment']['level']
                    print(f"   Emergency Level: {emergency_level}")
                
                if 'gamification' in results:
                    points = results['gamification']['points']
                    print(f"   Points Earned: {points}")
            else:
                print("❌ Could not load test image")
        else:
            print("❌ Test image not found")
    else:
        # Live mode
        system = SmartPPEComplianceSystem(camera_id=args.camera, enable_all_features=not args.basic)
        system.run()

if __name__ == "__main__":
    main()
