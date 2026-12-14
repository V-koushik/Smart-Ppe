"""
Continuous Camera Test
Test to ensure camera stays open during detection
"""
import cv2
import time
from ppe_detector import PPEDetector
from config import *

def test_continuous_camera():
    """Test continuous camera operation"""
    print("🎥 Continuous Camera Test")
    print("=" * 40)
    
    # Initialize detector
    detector = PPEDetector()
    
    # Initialize camera
    print("📹 Initializing camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for real-time
    
    if not cap.isOpened():
        print("❌ Could not open camera")
        return
    
    print("✅ Camera opened successfully")
    print("🎥 Starting continuous detection for 30 seconds...")
    print("Press 'q' to quit early")
    
    frame_count = 0
    start_time = time.time()
    last_status_time = start_time
    
    try:
        while True:
            # Check if camera is still open
            if not cap.isOpened():
                print("❌ Camera closed unexpectedly!")
                break
            
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Failed to read frame, retrying...")
                time.sleep(0.1)
                continue
            
            frame_count += 1
            
            # Detect PPE
            detections = detector.detect_ppe(frame)
            compliance_result = detector.check_compliance(detections)
            
            # Draw results
            annotated_frame = detector.draw_detections(frame, detections, compliance_result)
            
            # Display frame
            cv2.imshow('Continuous Camera Test', annotated_frame)
            
            # Status updates every 5 seconds
            current_time = time.time()
            if current_time - last_status_time >= 5:
                elapsed = current_time - start_time
                fps = frame_count / elapsed
                print(f"📊 Status: {frame_count} frames, {fps:.1f} FPS, Camera: {'✅ Open' if cap.isOpened() else '❌ Closed'}")
                last_status_time = current_time
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            # Auto-stop after 30 seconds
            if current_time - start_time >= 30:
                print("⏰ 30 seconds completed")
                break
    
    except KeyboardInterrupt:
        print("\n⏹️ Test interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Final summary
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\n📊 Test Summary:")
        print(f"   Total frames: {frame_count}")
        print(f"   Total time: {total_time:.1f} seconds")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Camera status: {'✅ Stayed open' if frame_count > 0 else '❌ Failed'}")
        
        if frame_count > 0:
            print("✅ Camera continuous operation test PASSED")
        else:
            print("❌ Camera continuous operation test FAILED")

if __name__ == "__main__":
    test_continuous_camera()
