"""
Live PPE Detection Launcher
Simple interface to start live detection
"""
import cv2
import sys
import os
from ppe_detector import PPEDetector
from config import *

def check_camera():
    """Check if camera is available"""
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        cap.release()
        return ret
    return False

def run_live_detection(camera_id=0, mode='basic'):
    """Run live PPE detection"""
    print("🛡️ Smart PPE Compliance Checker - Live Detection")
    print("=" * 50)
    
    # Check camera availability
    print("📹 Checking camera...")
    if not check_camera():
        print("❌ Camera not available. Please check your camera connection.")
        return
    
    print("✅ Camera detected")
    
    # Initialize detector
    print("📡 Initializing PPE detector...")
    detector = PPEDetector()
    
    # Initialize camera
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("🎥 Starting live detection...")
    print("Press 'q' to quit, 's' to save frame, 'r' to change role")
    
    frame_count = 0
    fps_counter = 0
    fps_start_time = cv2.getTickCount()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            frame_count += 1
            
            # Detect PPE
            detections = detector.detect_ppe(frame)
            compliance_result = detector.check_compliance(detections)
            
            # Draw results
            annotated_frame = detector.draw_detections(frame, detections, compliance_result)
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter % 30 == 0:
                fps_end_time = cv2.getTickCount()
                fps = 30.0 / ((fps_end_time - fps_start_time) / cv2.getTickFrequency())
                fps_start_time = fps_end_time
                print(f"📊 FPS: {fps:.1f}, Frame: {frame_count}, Compliance: {compliance_result['compliant']}")
            
            # Display frame
            cv2.imshow('Live PPE Detection', annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = cv2.getTickCount()
                filename = OUTPUT_DIR / f"live_capture_{timestamp}.jpg"
                cv2.imwrite(str(filename), annotated_frame)
                print(f"💾 Frame saved to {filename}")
            elif key == ord('r'):
                # Show role options
                print("\n👷 Available roles:")
                for i, role in enumerate(COMPLIANCE_RULES.keys()):
                    print(f"  {i+1}. {role}")
                print("  (Role change not implemented in basic mode)")
    
    except KeyboardInterrupt:
        print("\n⏹️ Stopping detection...")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Live detection stopped")

def main():
    """Main function"""
    print("🚀 Live Detection Options:")
    print("1. Basic Live Detection (PPE only)")
    print("2. Advanced Live Detection (All features)")
    print("3. Web Dashboard (Browser-based)")
    print("4. Exit")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-4): ").strip()
            
            if choice == '1':
                run_live_detection(mode='basic')
                break
            elif choice == '2':
                print("🔄 Starting advanced live detection...")
                os.system("python main_app.py")
                break
            elif choice == '3':
                print("🌐 Starting web dashboard...")
                os.system("streamlit run dashboard.py")
                break
            elif choice == '4':
                print("👋 Goodbye!")
                break
            else:
                print("❌ Invalid choice. Please enter 1-4.")
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
