"""
Simple Live PPE Detection
Optimized for real-time performance
"""
import cv2
import time
from ppe_detector import PPEDetector
from config import *

def run_simple_live_detection():
    """Run simple live PPE detection"""
    print("🛡️ Simple Live PPE Detection")
    print("=" * 40)
    
    # Initialize detector
    print("📡 Loading PPE detector...")
    detector = PPEDetector()
    
    # Initialize camera
    print("📹 Initializing camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("❌ Could not open camera")
        return
    
    print("✅ Camera ready")
    print("🎥 Starting live detection...")
    print("Controls:")
    print("  'q' - Quit")
    print("  's' - Save current frame")
    print("  'r' - Show role info")
    print("  'c' - Show compliance rules")
    
    frame_count = 0
    start_time = time.time()
    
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
            
            # Add frame info
            cv2.putText(annotated_frame, f"Frame: {frame_count}", 
                       (10, annotated_frame.shape[0] - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Calculate and show FPS
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                print(f"📊 FPS: {fps:.1f}, Detections: {len(detections)}, Compliance: {compliance_result['compliant']}")
            
            # Display frame
            cv2.imshow('Live PPE Detection', annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save frame
                timestamp = int(time.time())
                filename = OUTPUT_DIR / f"live_save_{timestamp}.jpg"
                cv2.imwrite(str(filename), annotated_frame)
                print(f"💾 Frame saved: {filename}")
            elif key == ord('r'):
                # Show role info
                print("\n👷 Available Roles:")
                for role, rules in COMPLIANCE_RULES.items():
                    print(f"  {role}: {', '.join(rules['required'])}")
            elif key == ord('c'):
                # Show compliance info
                print(f"\n📊 Current Compliance:")
                print(f"  Status: {'✅ COMPLIANT' if compliance_result['compliant'] else '❌ NON-COMPLIANT'}")
                print(f"  Score: {compliance_result['score']:.1f}%")
                if compliance_result['missing_items']:
                    print(f"  Missing: {', '.join(compliance_result['missing_items'])}")
                if compliance_result['violations']:
                    print(f"  Violations: {', '.join(compliance_result['violations'])}")
    
    except KeyboardInterrupt:
        print("\n⏹️ Stopping detection...")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\n📊 Session Summary:")
        print(f"   Frames processed: {frame_count}")
        print(f"   Total time: {elapsed:.1f} seconds")
        print(f"   Average FPS: {avg_fps:.1f}")
        print("✅ Live detection completed")

if __name__ == "__main__":
    run_simple_live_detection()
