"""
Live Dashboard with Camera Integration
Optimized for Streamlit live detection
"""
import streamlit as st
import cv2
import numpy as np
import time
import threading
from datetime import datetime
from ppe_detector import PPEDetector
from config import *
import queue
import os
from worker_reports import WorkerReportGenerator

def detect_available_cameras():
    """Detect available camera indices"""
    available_cameras = []
    for i in range(5):  # Check first 5 camera indices
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                available_cameras.append(i)
            cap.release()
    return available_cameras

class LiveDetectionManager:
    def __init__(self):
        self.detector = PPEDetector()
        self.cap = None
        self.running = False
        self.frame_queue = queue.Queue(maxsize=5)
        self.stats_queue = queue.Queue(maxsize=5)
        
    def start_camera(self, camera_id=0):
        """Start camera capture"""
        try:
            print(f"📹 Initializing camera {camera_id}...")
            self.cap = cv2.VideoCapture(camera_id)
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size for real-time
            
            # Test camera
            if self.cap.isOpened():
                ret, test_frame = self.cap.read()
                if ret:
                    print(f"✅ Camera {camera_id} initialized successfully")
                    print(f"   Resolution: {test_frame.shape[1]}x{test_frame.shape[0]}")
                    self.running = True
                    return True
                else:
                    print("❌ Camera opened but failed to read frame")
                    self.cap.release()
                    self.cap = None
                    return False
            else:
                print(f"❌ Failed to open camera {camera_id}")
                print(f"   Camera {camera_id} may not exist or is being used by another application")
                if self.cap:
                    self.cap.release()
                    self.cap = None
                return False
        except Exception as e:
            print(f"❌ Camera error: {e}")
            if self.cap:
                self.cap.release()
                self.cap = None
            return False
    
    def stop_camera(self):
        """Stop camera capture"""
        self.running = False
        if self.cap:
            self.cap.release()
    
    def capture_frames(self, worker_role="general_worker"):
        """Capture and process frames in background thread"""
        frame_count = 0
        start_time = time.time()
        
        # Ensure camera is open and ready
        if not self.cap or not self.cap.isOpened():
            st.error("❌ Camera not available")
            return
        
        print(f"🎥 Starting continuous camera capture for role: {worker_role}")
        
        while self.running and self.cap and self.cap.isOpened():
            try:
                ret, frame = self.cap.read()
                if not ret:
                    print("⚠️ Failed to read frame, retrying...")
                    time.sleep(0.1)
                    continue
                
                frame_count += 1
                
                # Detect PPE
                detections = self.detector.detect_ppe(frame)
                compliance_result = self.detector.check_compliance(detections, worker_role)
                
                # Draw detections
                annotated_frame = self.detector.draw_detections(frame, detections, compliance_result)
                
                # Convert BGR to RGB
                annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                
                # Calculate stats
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                
                stats = {
                    "fps": fps,
                    "frame_count": frame_count,
                    "compliant": compliance_result['compliant'],
                    "score": compliance_result['score'],
                    "detections": len(detections),
                    "missing_items": len(compliance_result['missing_items']),
                    "violations": len(compliance_result['violations']),
                    "missing_list": compliance_result['missing_items'],
                    "violations_list": compliance_result['violations']
                }
                
                # Add to queues (non-blocking)
                try:
                    self.frame_queue.put_nowait(annotated_frame_rgb)
                    self.stats_queue.put_nowait(stats)
                except queue.Full:
                    # Remove old frames if queue is full
                    try:
                        self.frame_queue.get_nowait()
                        self.stats_queue.get_nowait()
                        self.frame_queue.put_nowait(annotated_frame_rgb)
                        self.stats_queue.put_nowait(stats)
                    except queue.Empty:
                        pass
                
                # Update session summary
                if 'session_summary' in st.session_state:
                    summary = st.session_state.session_summary
                    summary['total_frames'] += 1
                    if compliance_result['compliant']:
                        summary['compliant_frames'] += 1
                    
                    # Track missing items
                    for item in compliance_result['missing_items']:
                        summary['missing_items_count'][item] = summary['missing_items_count'].get(item, 0) + 1
                    
                    # Track violations
                    for violation in compliance_result['violations']:
                        summary['violations_count'][violation] = summary['violations_count'].get(violation, 0) + 1
                    
                    # Keep last few detections
                    summary['last_detections'].append({
                        'frame': frame_count,
                        'compliant': compliance_result['compliant'],
                        'score': compliance_result['score'],
                        'missing_items': compliance_result['missing_items'],
                        'violations': compliance_result['violations']
                    })
                    
                    # Keep only last 10 detections
                    if len(summary['last_detections']) > 10:
                        summary['last_detections'] = summary['last_detections'][-10:]
                
                # Log detection periodically
                if frame_count % 30 == 0:
                    self.detector.log_detection(detections, compliance_result)
                    print(f"📊 Processed {frame_count} frames, FPS: {fps:.1f}")
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                print(f"❌ Error in capture loop: {e}")
                time.sleep(0.1)
                continue
        
        print("🛑 Camera capture stopped")

def main():
    """Main dashboard function"""
    st.set_page_config(
        page_title="Live PPE Detection",
        page_icon="🎥",
        layout="wide"
    )
    
    st.title("🛡️ Live PPE Compliance Detection")
    st.markdown("---")
    
    # Initialize session state
    if 'detection_manager' not in st.session_state:
        st.session_state.detection_manager = LiveDetectionManager()
    
    if 'camera_running' not in st.session_state:
        st.session_state.camera_running = False
    
    if 'capture_thread' not in st.session_state:
        st.session_state.capture_thread = None
    
    if 'session_summary' not in st.session_state:
        st.session_state.session_summary = {
            'total_frames': 0,
            'compliant_frames': 0,
            'missing_items_count': {},
            'violations_count': {},
            'last_detections': [],
            'session_start_time': None
        }
    
    # Detect available cameras
    available_cameras = detect_available_cameras()
    
    # Sidebar controls
    with st.sidebar:
        st.header("🎛️ Controls")
        
        # Camera selection
        col1, col2 = st.columns([3, 1])
        with col1:
            if available_cameras:
                camera_id = st.selectbox("Camera ID", available_cameras, index=0)
                st.info(f"📹 Available cameras: {available_cameras}")
            else:
                st.error("❌ No cameras detected!")
                camera_id = 0
        
        with col2:
            if st.button("🔄", help="Refresh camera list"):
                st.rerun()
        
        # Worker role selection
        worker_role = st.selectbox("Worker Role", list(COMPLIANCE_RULES.keys()), index=0)
        
        # Start/Stop button
        if st.button("🎥 Start Live Detection" if not st.session_state.camera_running else "⏹️ Stop Detection", 
                    type="primary" if not st.session_state.camera_running else "secondary"):
            
            if not st.session_state.camera_running:
                # Start detection
                if st.session_state.detection_manager.start_camera(camera_id):
                    st.session_state.camera_running = True
                    # Reset session summary
                    st.session_state.session_summary = {
                        'total_frames': 0,
                        'compliant_frames': 0,
                        'missing_items_count': {},
                        'violations_count': {},
                        'last_detections': [],
                        'session_start_time': time.time()
                    }
                    st.session_state.capture_thread = threading.Thread(
                        target=st.session_state.detection_manager.capture_frames,
                        args=(worker_role,),
                        daemon=True
                    )
                    st.session_state.capture_thread.start()
                    st.success("✅ Live detection started!")
                else:
                    st.error(f"❌ Failed to start camera {camera_id}")
                    st.error("💡 Try refreshing the camera list or check if the camera is being used by another application")
            else:
                # Stop detection
                st.session_state.detection_manager.stop_camera()
                st.session_state.camera_running = False
                st.success("⏹️ Live detection stopped!")
                st.rerun()  # Refresh to show summary
        
        # Status
        st.markdown("---")
        st.subheader("📊 Status")
        if st.session_state.camera_running:
            st.success("🟢 Camera Active")
        else:
            st.info("🔴 Camera Inactive")
        
        # Role info
        st.markdown("---")
        st.subheader("👷 Role Requirements")
        role_rules = COMPLIANCE_RULES.get(worker_role, {})
        st.write(f"**Required PPE:**")
        for item in role_rules.get('required', []):
            st.write(f"• {item}")
        st.write(f"**Forbidden:**")
        for item in role_rules.get('forbidden', []):
            st.write(f"• {item}")
        
        # Worker Reports Section
        st.markdown("---")
        st.subheader("📊 Worker Reports")
        
        # Initialize report generator
        if 'report_generator' not in st.session_state:
            st.session_state.report_generator = WorkerReportGenerator()
        
        # Worker selection for reports
        available_workers = st.session_state.report_generator.get_available_workers()
        if available_workers:
            selected_worker = st.selectbox("Select Worker", available_workers, key="worker_select")
            report_days = st.slider("Report Period (days)", 1, 90, 30, key="report_days")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📄 Generate HTML Report", key="html_report"):
                    with st.spinner("Generating HTML report..."):
                        try:
                            filepath = st.session_state.report_generator.save_worker_report(
                                selected_worker, report_days, 'html'
                            )
                            if filepath:
                                with open(filepath, 'rb') as f:
                                    st.download_button(
                                        label="📥 Download HTML Report",
                                        data=f.read(),
                                        file_name=f"worker_report_{selected_worker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                        mime="text/html"
                                    )
                                st.success(f"✅ HTML report generated for {selected_worker}")
                        except Exception as e:
                            st.error(f"❌ Error generating report: {e}")
            
            with col2:
                if st.button("📊 Generate JSON Report", key="json_report"):
                    with st.spinner("Generating JSON report..."):
                        try:
                            filepath = st.session_state.report_generator.save_worker_report(
                                selected_worker, report_days, 'json'
                            )
                            if filepath:
                                with open(filepath, 'rb') as f:
                                    st.download_button(
                                        label="📥 Download JSON Report",
                                        data=f.read(),
                                        file_name=f"worker_report_{selected_worker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                        mime="application/json"
                                    )
                                st.success(f"✅ JSON report generated for {selected_worker}")
                        except Exception as e:
                            st.error(f"❌ Error generating report: {e}")
            
            # Quick summary
            if st.button("📈 Show Quick Summary", key="quick_summary"):
                with st.spinner("Loading summary..."):
                    try:
                        summary = st.session_state.report_generator.generate_worker_summary(
                            selected_worker, report_days
                        )
                        
                        st.markdown("### 📊 Quick Summary")
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Compliance Rate", f"{summary['compliance_rate']:.1f}%")
                        with col2:
                            st.metric("Total Frames", summary['total_frames'])
                        with col3:
                            st.metric("Violations", summary['violations_count'])
                        
                        if summary['missing_items']:
                            st.write("**Most Missing Items:**")
                            for item, count in sorted(summary['missing_items'].items(), key=lambda x: x[1], reverse=True)[:3]:
                                st.write(f"• {item}: {count} times")
                        
                        if summary['violations']:
                            st.write("**Most Common Violations:**")
                            for violation, count in sorted(summary['violations'].items(), key=lambda x: x[1], reverse=True)[:3]:
                                st.write(f"• {violation}: {count} times")
                                
                    except Exception as e:
                        st.error(f"❌ Error loading summary: {e}")
        else:
            st.info("No worker data available. Start detection to generate reports.")
    
    # Main content area
    if st.session_state.camera_running:
        # Create columns for live feed and stats
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📹 Live Camera Feed")
            live_placeholder = st.empty()
            
            # Display live feed
            if not st.session_state.detection_manager.frame_queue.empty():
                try:
                    frame = st.session_state.detection_manager.frame_queue.get_nowait()
                    live_placeholder.image(frame, caption="Live PPE Detection", use_column_width=True)
                except queue.Empty:
                    pass
        
        with col2:
            st.subheader("📊 Live Statistics")
            stats_placeholder = st.empty()
            
            # Display stats
            if not st.session_state.detection_manager.stats_queue.empty():
                try:
                    stats = st.session_state.detection_manager.stats_queue.get_nowait()
                    
                    # Create metrics
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("FPS", f"{stats['fps']:.1f}")
                        st.metric("Frames", stats['frame_count'])
                    with col_b:
                        st.metric("Detections", stats['detections'])
                        st.metric("Score", f"{stats['score']:.1f}%")
                    
                    # Compliance status
                    if stats['compliant']:
                        st.success("✅ COMPLIANT")
                    else:
                        st.error("❌ NON-COMPLIANT")
                    
                    # Missing items
                    if stats['missing_list']:
                        st.warning("⚠️ Missing Items:")
                        for item in stats['missing_list']:
                            st.write(f"• {item}")
                    
                    # Violations
                    if stats['violations_list']:
                        st.error("🚨 Violations:")
                        for violation in stats['violations_list']:
                            st.write(f"• {violation}")
                    
                except queue.Empty:
                    pass
        
        # Auto-refresh
        time.sleep(0.1)
        st.rerun()
    
    else:
        # Show session summary if we have data, otherwise welcome screen
        if st.session_state.session_summary['total_frames'] > 0:
            # Session Summary
            st.markdown("## 📊 Session Summary")
            st.markdown("---")
            
            summary = st.session_state.session_summary
            session_duration = time.time() - summary['session_start_time'] if summary['session_start_time'] else 0
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Frames", summary['total_frames'])
            with col2:
                compliance_rate = (summary['compliant_frames'] / summary['total_frames'] * 100) if summary['total_frames'] > 0 else 0
                st.metric("Compliance Rate", f"{compliance_rate:.1f}%")
            with col3:
                st.metric("Session Duration", f"{session_duration:.1f}s")
            with col4:
                avg_fps = summary['total_frames'] / session_duration if session_duration > 0 else 0
                st.metric("Average FPS", f"{avg_fps:.1f}")
            
            st.markdown("---")
            
            # Missing PPE Analysis
            if summary['missing_items_count']:
                st.subheader("⚠️ Missing PPE Items Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Most Frequently Missing:**")
                    sorted_missing = sorted(summary['missing_items_count'].items(), key=lambda x: x[1], reverse=True)
                    for item, count in sorted_missing[:5]:
                        percentage = (count / summary['total_frames']) * 100
                        st.write(f"• **{item}**: {count} times ({percentage:.1f}%)")
                
                with col2:
                    st.write("**Recommendations:**")
                    for item, count in sorted_missing[:3]:
                        if item == "Hardhat":
                            st.write(f"• **Wear a hard hat** - Required for head protection")
                        elif item == "Safety Vest":
                            st.write(f"• **Put on safety vest** - High visibility required")
                        elif item == "Mask":
                            st.write(f"• **Use protective mask** - Respiratory protection needed")
                        elif item == "Safety Gloves":
                            st.write(f"• **Wear safety gloves** - Hand protection required")
                        elif item == "Safety Boots":
                            st.write(f"• **Wear safety boots** - Foot protection required")
            
            # Violations Analysis
            if summary['violations_count']:
                st.subheader("🚨 Violations Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Violation Types:**")
                    sorted_violations = sorted(summary['violations_count'].items(), key=lambda x: x[1], reverse=True)
                    for violation, count in sorted_violations:
                        percentage = (count / summary['total_frames']) * 100
                        st.write(f"• **{violation}**: {count} times ({percentage:.1f}%)")
                
                with col2:
                    st.write("**Action Required:**")
                    for violation, count in sorted_violations[:3]:
                        if "NO-Hardhat" in violation:
                            st.write(f"• **Remove non-compliant headgear** - Replace with approved hard hat")
                        elif "NO-Safety Vest" in violation:
                            st.write(f"• **Remove non-compliant clothing** - Wear approved safety vest")
                        elif "NO-Mask" in violation:
                            st.write(f"• **Remove non-compliant mask** - Use approved respiratory protection")
            
            # Overall Assessment
            st.subheader("📋 Overall Assessment")
            if compliance_rate >= 90:
                st.success("🟢 **EXCELLENT COMPLIANCE** - Keep up the great work!")
            elif compliance_rate >= 75:
                st.warning("🟡 **GOOD COMPLIANCE** - Minor improvements needed")
            elif compliance_rate >= 50:
                st.error("🟠 **POOR COMPLIANCE** - Significant improvements required")
            else:
                st.error("🔴 **CRITICAL COMPLIANCE** - Immediate action required!")
            
            # Action Items
            st.subheader("📝 Action Items")
            if summary['missing_items_count']:
                st.write("**Immediate Actions:**")
                for item, count in sorted(summary['missing_items_count'].items(), key=lambda x: x[1], reverse=True)[:3]:
                    st.write(f"1. Ensure all workers have proper **{item}**")
                    st.write(f"2. Conduct safety briefing on **{item}** requirements")
                    st.write(f"3. Implement regular **{item}** checks")
            
            # Reset button
            if st.button("🔄 Start New Session", type="primary"):
                st.session_state.session_summary = {
                    'total_frames': 0,
                    'compliant_frames': 0,
                    'missing_items_count': {},
                    'violations_count': {},
                    'last_detections': [],
                    'session_start_time': None
                }
                st.rerun()
        
        else:
            # Welcome screen
            st.markdown("""
            ## 🎯 Welcome to Live PPE Detection
            
            This system provides real-time monitoring of Personal Protective Equipment (PPE) compliance.
            
            ### 🚀 Getting Started:
            1. **Select your camera** from the sidebar
            2. **Choose the worker role** for appropriate compliance rules
            3. **Click "Start Live Detection"** to begin monitoring
            4. **View real-time results** in the live feed
            
            ### 📊 Features:
            - **Real-time PPE detection** (helmets, vests, masks)
            - **Compliance checking** based on worker roles
            - **Live statistics** and performance metrics
            - **Automatic logging** of violations and compliance
            - **Visual indicators** for missing PPE items
            
            ### 🎮 Controls:
            - Use the sidebar to configure camera and role settings
            - Start/stop detection with the control button
            - View live statistics and compliance status
            """)
            
            # Show sample detection
            st.subheader("📸 Sample Detection")
            sample_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
            
            if os.path.exists(sample_image_path):
                sample_image = cv2.imread(sample_image_path)
                sample_image_rgb = cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB)
                st.image(sample_image_rgb, caption="Sample PPE Detection", use_container_width=True)
                
                # Show detection results
                detector = PPEDetector()
                detections = detector.detect_ppe(sample_image)
                compliance = detector.check_compliance(detections)
                
                st.write(f"**Detections:** {len(detections)}")
                st.write(f"**Compliance:** {'✅ COMPLIANT' if compliance['compliant'] else '❌ NON-COMPLIANT'}")
                st.write(f"**Score:** {compliance['score']:.1f}%")

if __name__ == "__main__":
    main()
