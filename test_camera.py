"""
Camera Test Script
Test if your camera is working properly
"""
import cv2
import sys

def test_camera(camera_id=0):
    """Test camera functionality"""
    print(f"📹 Testing camera {camera_id}...")
    
    # Try to open camera
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"❌ Could not open camera {camera_id}")
        print("💡 Try different camera IDs: 0, 1, 2, etc.")
        return False
    
    print("✅ Camera opened successfully")
    
    # Get camera properties
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"📊 Camera properties:")
    print(f"   Resolution: {int(width)}x{int(height)}")
    print(f"   FPS: {fps}")
    
    # Test frame capture
    print("📸 Testing frame capture...")
    ret, frame = cap.read()
    
    if not ret:
        print("❌ Failed to capture frame")
        cap.release()
        return False
    
    print("✅ Frame captured successfully")
    print(f"   Frame shape: {frame.shape}")
    
    # Show frame for 3 seconds
    print("👀 Showing camera feed for 3 seconds...")
    print("   (Press any key to close early)")
    
    import time
    start_time = time.time()
    
    while time.time() - start_time < 3:
        ret, frame = cap.read()
        if ret:
            cv2.imshow('Camera Test', frame)
            if cv2.waitKey(1) & 0xFF != 255:  # Any key pressed
                break
        else:
            print("❌ Failed to read frame during test")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("✅ Camera test completed successfully!")
    return True

def main():
    """Main function"""
    print("📹 Camera Test Utility")
    print("=" * 30)
    
    # Test different camera IDs
    for camera_id in range(3):  # Test cameras 0, 1, 2
        print(f"\n🔍 Testing camera {camera_id}...")
        if test_camera(camera_id):
            print(f"✅ Camera {camera_id} is working!")
            print(f"💡 You can use camera {camera_id} for live detection")
            break
    else:
        print("❌ No working cameras found")
        print("💡 Please check your camera connection and drivers")

if __name__ == "__main__":
    main()
