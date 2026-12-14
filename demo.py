"""
Smart PPE Compliance Checker - Demo Script
Simplified version for demonstration
"""
import cv2
import numpy as np
from ppe_detector import PPEDetector
from config import *
import os
from datetime import datetime

def run_demo():
    """Run a simple demo of the PPE compliance system"""
    print("🛡️ Smart PPE Compliance Checker - Demo")
    print("=" * 50)
    
    # Initialize detector
    print("📡 Initializing PPE detector...")
    detector = PPEDetector()
    
    # Test with sample image
    test_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
    
    if not os.path.exists(test_image_path):
        print("❌ Test image not found. Please ensure the model files are in place.")
        return
    
    print("🖼️ Loading test image...")
    frame = cv2.imread(test_image_path)
    
    if frame is None:
        print("❌ Could not load test image")
        return
    
    print("🔍 Detecting PPE items...")
    detections = detector.detect_ppe(frame)
    
    print("📊 Checking compliance...")
    compliance_result = detector.check_compliance(detections)
    
    print("🎨 Drawing results...")
    annotated_frame = detector.draw_detections(frame, detections, compliance_result)
    
    # Save result
    output_path = OUTPUT_DIR / "demo_result.jpg"
    cv2.imwrite(str(output_path), annotated_frame)
    
    # Print results
    print("\n📋 Detection Results:")
    print(f"   Total detections: {len(detections)}")
    print(f"   Compliance: {'✅ COMPLIANT' if compliance_result['compliant'] else '❌ NON-COMPLIANT'}")
    print(f"   Score: {compliance_result['score']:.1f}%")
    
    if detections:
        print("\n🔍 Detected Items:")
        for i, det in enumerate(detections, 1):
            print(f"   {i}. {det['class']}: {det['confidence']:.2f}")
    
    if compliance_result['missing_items']:
        print(f"\n❌ Missing Items: {', '.join(compliance_result['missing_items'])}")
    
    if compliance_result['violations']:
        print(f"\n⚠️ Violations: {', '.join(compliance_result['violations'])}")
    
    print(f"\n💾 Result saved to: {output_path}")
    
    # Log the detection
    detector.log_detection(detections, compliance_result, str(test_image_path))
    print("📝 Detection logged to CSV")
    
    print("\n✅ Demo completed successfully!")
    print("\n🚀 To run the full system:")
    print("   python main_app.py --basic    # Basic mode")
    print("   python main_app.py            # Advanced mode")
    print("   streamlit run dashboard.py    # Web dashboard")

def show_available_features():
    """Show available features and modules"""
    print("\n🛠️ Available Features:")
    print("=" * 30)
    
    features = [
        ("Basic PPE Detection", "ppe_detector.py", "✅ Ready"),
        ("Real-time Processing", "realtime_processor.py", "✅ Ready"),
        ("Web Dashboard", "dashboard.py", "✅ Ready"),
        ("PPE Condition Monitoring", "condition_monitor.py", "✅ Ready"),
        ("Behavior Analysis", "behavior_analyzer.py", "✅ Ready"),
        ("Role Management", "role_manager.py", "✅ Ready"),
        ("Privacy Protection", "privacy_manager.py", "✅ Ready"),
        ("Analytics Engine", "analytics_engine.py", "✅ Ready"),
        ("Emergency System", "emergency_system.py", "✅ Ready"),
        ("Gamification", "gamification_system.py", "✅ Ready"),
        ("Comprehensive App", "main_app.py", "⚠️ Memory intensive")
    ]
    
    for feature, module, status in features:
        print(f"   {status} {feature}")
        print(f"      Module: {module}")
    
    print(f"\n📊 System Status:")
    print(f"   Model: {'✅ Loaded' if os.path.exists(MODEL_PATH) else '❌ Not found'}")
    print(f"   Logs Directory: {'✅ Exists' if LOGS_DIR.exists() else '❌ Missing'}")
    print(f"   Output Directory: {'✅ Exists' if OUTPUT_DIR.exists() else '❌ Missing'}")

def show_usage_examples():
    """Show usage examples"""
    print("\n📚 Usage Examples:")
    print("=" * 20)
    
    examples = [
        ("Basic Detection", "python ppe_detector.py"),
        ("Real-time Monitoring", "python realtime_processor.py"),
        ("Web Dashboard", "streamlit run dashboard.py"),
        ("Condition Monitoring", "python condition_monitor.py"),
        ("Behavior Analysis", "python behavior_analyzer.py"),
        ("Role Management", "python role_manager.py"),
        ("Privacy Demo", "python privacy_manager.py"),
        ("Analytics", "python analytics_engine.py"),
        ("Emergency System", "python emergency_system.py"),
        ("Gamification", "python gamification_system.py"),
        ("Comprehensive Demo", "python main_app.py --test")
    ]
    
    for description, command in examples:
        print(f"   {description}:")
        print(f"      {command}")
        print()

if __name__ == "__main__":
    try:
        run_demo()
        show_available_features()
        show_usage_examples()
    except Exception as e:
        print(f"❌ Demo error: {e}")
        print("Please check that all dependencies are installed and model files are in place.")
