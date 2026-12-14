
"""
Smart PPE Compliance Checker - Web Dashboard
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import time
import json
from pathlib import Path
import cv2
import numpy as np
from ppe_detector import PPEDetector
from config import *


from worker_reports import WorkerReportGenerator

# Page configuration
st.set_page_config(
    page_title="Smart PPE Compliance Checker",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .compliant {
        color: #28a745;
        font-weight: bold;
    }
    .non-compliant {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=60)  # Cache for 60 seconds to allow data refresh
def load_compliance_data():
    """Load compliance data from CSV"""
    csv_path = LOG_SETTINGS['csv_file']
    if not os.path.exists(csv_path):
        # Generate sample data for demonstration
        return generate_sample_data()
    
    try:
        # Read the CSV file with proper error handling
        df = pd.read_csv(csv_path, on_bad_lines='skip')
        
        # Clean up the data
        if df.empty:
            return generate_sample_data()
            
        # Ensure we have the expected columns
        expected_cols = [
            'timestamp', 'compliant', 'score', 'missing_items',
            'violations', 'detected_items', 'detection_count', 'source'
        ]
        
        # Add missing columns with default values
        for col in expected_cols:
            if col not in df.columns:
                if col == 'compliant':
                    df[col] = False
                elif col == 'score':
                    df[col] = 0.0
                elif col == 'detection_count':
                    df[col] = 0
                else:
                    df[col] = ''
        
        # Parse and coerce types
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        if 'compliant' in df.columns:
            df['compliant'] = (
                df['compliant'].astype(str).str.strip().str.lower().map({'true': True, 'false': False})
            )
        if 'score' in df.columns:
            df['score'] = pd.to_numeric(df['score'], errors='coerce').fillna(0)
        if 'detection_count' in df.columns:
            df['detection_count'] = pd.to_numeric(df['detection_count'], errors='coerce').fillna(0)
            
        # Remove rows with invalid timestamps
        df = df.dropna(subset=['timestamp'])
        
        return df
    except Exception as e:
        st.warning(f"Error loading data: {e}. Using sample data for demonstration.")
        return generate_sample_data()

def generate_sample_data():
    """Generate sample data for demonstration"""
    import random
    from datetime import datetime, timedelta
    
    # Generate sample data for the last 7 days
    sample_data = []
    base_time = datetime.now() - timedelta(days=7)
    
    for i in range(100):
        timestamp = base_time + timedelta(hours=i*2)
        compliant = random.choice([True, True, True, False])  # 75% compliance rate
        score = random.uniform(60, 100) if compliant else random.uniform(0, 60)
        
        detected_items = random.sample(['Hardhat', 'Safety Vest', 'Mask', 'Person'], k=random.randint(1, 4))
        missing_items = [] if compliant else random.sample(['Hardhat', 'Safety Vest'], k=random.randint(1, 2))
        violations = [] if compliant else random.sample(['NO-Hardhat', 'NO-Safety Vest'], k=random.randint(1, 2))
        
        sample_data.append({
            'timestamp': timestamp,
            'compliant': compliant,
            'score': score,
            'missing_items': ', '.join(missing_items),
            'violations': ', '.join(violations),
            'detected_items': ', '.join(detected_items),
            'detection_count': len(detected_items),
            'source': 'sample_data'
        })
    
    return pd.DataFrame(sample_data)

def calculate_metrics(df):
    """Calculate key metrics from compliance data"""
    if df.empty:
        return {
            'total_detections': 0,
            'compliance_rate': 0,
            'avg_score': 0,
            'violations_today': 0
        }
    
    total_detections = len(df)
    compliant_detections = len(df[df['compliant'] == True])
    compliance_rate = (compliant_detections / total_detections * 100) if total_detections > 0 else 0
    avg_score = df['score'].mean() if 'score' in df.columns else 0
    
    # Today's violations
    today = datetime.now().date()
    today_data = df[df['timestamp'].dt.date == today]
    violations_today = len(today_data[today_data['compliant'] == False])
    
    return {
        'total_detections': total_detections,
        'compliance_rate': compliance_rate,
        'avg_score': avg_score,
        'violations_today': violations_today
    }

def create_compliance_trend_chart(df):
    """Create compliance trend chart"""
    if df.empty:
        return go.Figure()
    
    # Group by hour for trend analysis
    df_hourly = df.groupby(df['timestamp'].dt.floor('h')).agg({
        'compliant': 'mean',
        'score': 'mean'
    }).reset_index()
    
    fig = go.Figure()
    
    # Add compliance rate line
    fig.add_trace(go.Scatter(
        x=df_hourly['timestamp'],
        y=df_hourly['compliant'] * 100,
        mode='lines+markers',
        name='Compliance Rate (%)',
        line=dict(color='#28a745', width=3)
    ))
    
    # Add score line
    fig.add_trace(go.Scatter(
        x=df_hourly['timestamp'],
        y=df_hourly['score'],
        mode='lines+markers',
        name='Average Score',
        yaxis='y2',
        line=dict(color='#1f77b4', width=2)
    ))
    
    fig.update_layout(
        title='PPE Compliance Trends',
        xaxis_title='Time',
        yaxis=dict(title='Compliance Rate (%)', side='left'),
        yaxis2=dict(title='Average Score', side='right', overlaying='y'),
        hovermode='x unified'
    )
    
    return fig

def create_violation_analysis(df):
    """Create violation analysis chart"""
    if df.empty or 'missing_items' not in df.columns:
        return go.Figure()
    
    # Count missing items
    missing_items = []
    for items in df['missing_items'].dropna():
        if items and items != '':
            missing_items.extend([item.strip() for item in items.split(',')])
    
    if not missing_items:
        return go.Figure()
    
    missing_df = pd.DataFrame({'item': missing_items})
    item_counts = missing_df['item'].value_counts()
    
    fig = px.pie(
        values=item_counts.values,
        names=item_counts.index,
        title='Most Frequently Missing PPE Items'
    )
    
    return fig

def main():
    """Main dashboard function"""
    # Header
    st.markdown('<h1 class="main-header">🛡️ Smart PPE Compliance Checker</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("📊 Dashboard Controls")
    
    # Data refresh button
    if st.sidebar.button("🔄 Refresh Data", help="Click to refresh data from logs"):
        st.cache_data.clear()
        st.rerun()
    
    # Load data
    df = load_compliance_data()
    metrics = calculate_metrics(df)
    
    # Data source indicator
    if not df.empty and 'source' in df.columns:
        data_source = df['source'].iloc[0] if len(df) > 0 else 'unknown'
        if data_source == 'sample_data':
            st.sidebar.info("📊 Using sample data for demonstration")
        else:
            st.sidebar.success("📊 Using real compliance data")
    
    # Sidebar metrics
    st.sidebar.markdown("### 📈 Quick Stats")
    st.sidebar.metric("Total Detections", metrics['total_detections'])
    st.sidebar.metric("Compliance Rate", f"{metrics['compliance_rate']:.1f}%")
    st.sidebar.metric("Average Score", f"{metrics['avg_score']:.1f}%")
    st.sidebar.metric("Violations Today", metrics['violations_today'])
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "📈 Analytics", "🎥 Live Detection", "👷 Worker Reports", "⚙️ Settings"])
    
    with tab1:
        st.header("📊 Compliance Overview")
        
        if df.empty:
            st.warning("No compliance data available. Start the real-time monitoring to collect data.")
        else:
            # Key metrics cards
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Total Detections", metrics['total_detections'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                compliance_class = "compliant" if metrics['compliance_rate'] >= 80 else "non-compliant"
                st.markdown(f'<div class="{compliance_class}">Compliance Rate: {metrics["compliance_rate"]:.1f}%</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Average Score", f"{metrics['avg_score']:.1f}%")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Violations Today", metrics['violations_today'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Recent detections table
            st.subheader("📋 Recent Detections")
            if not df.empty:
                recent_df = df.tail(10).copy()
                
                # Format the data for better display
                display_df = recent_df[['timestamp', 'compliant', 'score', 'missing_items', 'violations']].copy()
                display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
                display_df['compliant'] = display_df['compliant'].map({True: '✅ Compliant', False: '❌ Non-Compliant'})
                display_df['score'] = display_df['score'].round(1).astype(str) + '%'
                display_df['missing_items'] = display_df['missing_items'].fillna('None')
                display_df['violations'] = display_df['violations'].fillna('None')
                
                # Rename columns for better display
                display_df.columns = ['Timestamp', 'Status', 'Score', 'Missing Items', 'Violations']
                
                st.dataframe(display_df, hide_index=True, use_container_width=True)
                
                # Download button for recent data
                csv_data = recent_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Recent Data",
                    data=csv_data,
                    file_name=f"recent_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            else:
                st.info("No detection data available. Run some detections to see data here.")
    
    with tab2:
        st.header("📈 Analytics & Trends")
        
        if df.empty:
            st.warning("No data available for analytics.")
        else:
            # Compliance trend
            st.subheader("📈 Compliance Trends")
            trend_fig = create_compliance_trend_chart(df)
            st.plotly_chart(trend_fig, use_container_width=True)
            
            # Violation analysis
            st.subheader("🔍 Violation Analysis")
            violation_fig = create_violation_analysis(df)
            if violation_fig.data:
                st.plotly_chart(violation_fig, use_container_width=True)
            else:
                st.info("No violation data available.")
            
            # Time-based analysis
            st.subheader("⏰ Time-based Analysis")
            if 'timestamp' in df.columns:
                df['hour'] = df['timestamp'].dt.hour
                hourly_compliance = df.groupby('hour')['compliant'].mean() * 100
                
                fig_hourly = px.bar(
                    x=hourly_compliance.index,
                    y=hourly_compliance.values,
                    title='Compliance Rate by Hour of Day',
                    labels={'x': 'Hour', 'y': 'Compliance Rate (%)'}
                )
                st.plotly_chart(fig_hourly, use_container_width=True)
    
    with tab3:
        st.header("🎥 Live Detection")
        
        # Live camera detection
        st.subheader("📹 Live Camera Feed")
        
        # Camera selection
        col1, col2 = st.columns(2)
        with col1:
            camera_id = st.selectbox("Select Camera", [0, 1, 2], index=0)
        with col2:
            worker_role = st.selectbox("Worker Role", list(COMPLIANCE_RULES.keys()), index=0)
        
        # Worker ID input
        worker_id_input = st.text_input("Worker ID (optional)", key="worker_id_input", help="Tag detections with a worker identifier for per-worker reports")
        
        # Start/Stop camera button
        if 'camera_running' not in st.session_state:
            st.session_state.camera_running = False
        
        if st.button("🎥 Start Live Detection" if not st.session_state.camera_running else "⏹️ Stop Detection"):
            st.session_state.camera_running = not st.session_state.camera_running
            st.rerun()
        
        # Live camera feed
        if st.session_state.camera_running:
            st.info("🎥 Live detection is running... Press 'Stop Detection' to stop.")
            
            # Create placeholder for live feed
            live_placeholder = st.empty()
            
            # Use top-level imports (avoid inner import that shadows module scope)
            
            # Initialize detector
            detector = PPEDetector()
            
            # Initialize camera
            cap = cv2.VideoCapture(camera_id)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            if cap.isOpened():
                # Create columns for live feed and info
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("📹 Live Camera Feed")
                    live_feed_placeholder = st.empty()
                
                with col2:
                    st.subheader("📊 Live Stats")
                    stats_placeholder = st.empty()
                
                # Live detection loop
                frame_count = 0
                start_time = time.time()
                
                # Ensure camera stays open
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for real-time
                
                while st.session_state.camera_running and cap.isOpened():
                    try:
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("⚠️ Failed to read frame, retrying...")
                            time.sleep(0.1)
                            continue
                        
                        frame_count += 1
                        
                        # Detect PPE
                        detections = detector.detect_ppe(frame)
                        compliance_result = detector.check_compliance(detections, worker_role)
                        
                        # Draw detections
                        annotated_frame = detector.draw_detections(frame, detections, compliance_result)
                        
                        # Convert BGR to RGB for Streamlit
                        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                        
                        # Display live feed
                        live_feed_placeholder.image(annotated_frame_rgb, caption="Live PPE Detection", use_column_width=True)
                        
                        # Display stats
                        elapsed = time.time() - start_time
                        fps = frame_count / elapsed if elapsed > 0 else 0
                        
                        stats_data = {
                            "FPS": f"{fps:.1f}",
                            "Frame Count": frame_count,
                            "Compliance": "✅ COMPLIANT" if compliance_result['compliant'] else "❌ NON-COMPLIANT",
                            "Score": f"{compliance_result['score']:.1f}%",
                            "Detections": len(detections),
                            "Missing Items": len(compliance_result['missing_items']),
                            "Violations": len(compliance_result['violations'])
                        }
                        
                        stats_placeholder.json(stats_data)
                        
                        # Log detection
                        if frame_count % 30 == 0:  # Log every 30 frames
                            detector.log_detection(
                                detections,
                                compliance_result,
                                worker_id=(worker_id_input.strip() if worker_id_input else None),
                                worker_role=worker_role
                            )
                        
                        # Small delay to prevent overwhelming the UI
                        time.sleep(0.1)
                        
                    except Exception as e:
                        st.error(f"❌ Detection error: {e}")
                        time.sleep(0.1)
                        continue
                
                # Only release camera when stopping
                if not st.session_state.camera_running:
                    cap.release()
            else:
                st.error("❌ Could not open camera. Please check your camera connection.")
        else:
            st.info("👆 Click 'Start Live Detection' to begin real-time PPE monitoring")
        
        # Image upload for testing
        st.subheader("📸 Test Detection")
        uploaded_file = st.file_uploader("Upload an image to test PPE detection", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file is not None:
            # Load image
            image_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
            image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Could not decode the uploaded image.")
                return
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Initialize detector
            detector = PPEDetector()
            
            # Process image
            with st.spinner("Processing image..."):
                detections = detector.detect_ppe(image)
                compliance = detector.check_compliance(detections)
                annotated_image = detector.draw_detections(image, detections, compliance)
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(annotated_image, caption="Detection Results", use_column_width=True)
            
            with col2:
                st.subheader("Detection Results")
                st.write(f"**Status:** {'✅ Compliant' if compliance['compliant'] else '❌ Non-Compliant'}")
                st.write(f"**Score:** {compliance['score']:.1f}%")
                
                if detections:
                    st.write("**Detected Items:**")
                    for det in detections:
                        st.write(f"- {det['class']}: {det['confidence']:.2f}")
                
                if compliance['missing_items']:
                    st.write("**Missing Items:**")
                    for item in compliance['missing_items']:
                        st.write(f"- ❌ {item}")
                
                if compliance['violations']:
                    st.write("**Violations:**")
                    for violation in compliance['violations']:
                        st.write(f"- ⚠️ {violation}")
    
    with tab4:
        st.header("👷 Worker Reports")
        
        # Initialize report generator
        if 'report_generator' not in st.session_state:
            st.session_state.report_generator = WorkerReportGenerator()
        
        # Worker selection
        available_workers = st.session_state.report_generator.get_available_workers()
        
        if available_workers:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                selected_worker = st.selectbox("Select Worker", available_workers, key="main_worker_select")
            
            with col2:
                report_days = st.slider("Report Period (days)", 1, 90, 30, key="main_report_days")
            
            # Generate and display summary
            if st.button("📊 Generate Worker Summary", key="main_summary"):
                with st.spinner("Generating summary..."):
                    try:
                        worker_arg = None if selected_worker == "All data" else selected_worker
                        summary = st.session_state.report_generator.generate_worker_summary(
                            worker_arg, report_days
                        )
                        
                        # Display metrics
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Compliance Rate", f"{summary['compliance_rate']:.1f}%")
                        with col2:
                            st.metric("Total Frames", summary['total_frames'])
                        with col3:
                            st.metric("Total Sessions", summary['total_sessions'])
                        with col4:
                            st.metric("Violations", summary['violations_count'])
                        
                        # Streaks
                        st.subheader("🔥 Streaks")
                        st.write(f"Current streak: {summary['trends'].get('current_streak_days', 0)} days")
                        st.write(f"Best streak: {summary['trends'].get('best_streak_days', 0)} days")

                        # Detailed analysis
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📈 Performance Trends")
                            if summary['daily_performance']:
                                daily_df = pd.DataFrame(summary['daily_performance'])
                                fig = px.line(daily_df, x='date', y='compliance_rate', 
                                            title=f'Daily Compliance Rate - {selected_worker}')
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info("No daily performance data available")
                        
                        with col2:
                            st.subheader("⚠️ Missing PPE Items")
                            if summary['missing_items']:
                                items_df = pd.DataFrame(list(summary['missing_items'].items()), 
                                                      columns=['Item', 'Count'])
                                fig = px.bar(items_df, x='Item', y='Count', 
                                           title=f'Missing Items - {selected_worker}')
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.success("No missing PPE items!")
                        
                        # Violations analysis
                        if summary['violations']:
                            st.subheader("🚨 Violations Analysis")
                            violations_df = pd.DataFrame(list(summary['violations'].items()), 
                                                        columns=['Violation', 'Count'])
                            fig = px.bar(violations_df, x='Violation', y='Count', 
                                       title=f'Violations - {selected_worker}')
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Heatmap
                        st.subheader("🗓️ Compliance Heatmap")
                        heatmap_img = st.session_state.report_generator.create_time_heatmap(None if selected_worker == "All data" else selected_worker, report_days)
                        if heatmap_img:
                            st.image(f"data:image/png;base64,{heatmap_img}")
                        else:
                            st.info("Not enough timestamp data for heatmap")

                        # Recommendations
                        st.subheader("💡 Recommendations")
                        recommendations = []
                        
                        if summary['compliance_rate'] < 90:
                            recommendations.append("Focus on improving overall compliance rate")
                        
                        if summary['missing_items']:
                            most_missing = max(summary['missing_items'].items(), key=lambda x: x[1])
                            recommendations.append(f"Address missing {most_missing[0]} (most frequent)")
                        
                        if summary['violations']:
                            most_violation = max(summary['violations'].items(), key=lambda x: x[1])
                            recommendations.append(f"Reduce {most_violation[0]} violations")
                        
                        if summary['trends'].get('improvement', 0) < 0:
                            recommendations.append("Performance is declining - review safety protocols")
                        
                        if recommendations:
                            for i, rec in enumerate(recommendations, 1):
                                st.write(f"{i}. {rec}")
                        else:
                            st.success("Excellent performance! Keep up the good work!")
                        
                    except Exception as e:
                        st.error(f"Error generating summary: {e}")
            
            # Download reports
            st.subheader("📥 Download Reports")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("📄 Download HTML Report", key="main_html"):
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
                        except Exception as e:
                            st.error(f"Error generating HTML report: {e}")
            
            with col2:
                if st.button("📊 Download JSON Report", key="main_json"):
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
                        except Exception as e:
                            st.error(f"Error generating JSON report: {e}")

            with col3:
                if st.button("📄 Download CSV (raw)", key="main_csv"):
                    df = st.session_state.report_generator.load_worker_data(selected_worker, report_days)
                    if not df.empty:
                        csv_bytes = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv_bytes,
                            file_name=f"worker_logs_{selected_worker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("No data to download for the selected period")
            
            # All workers summary
            st.subheader("📊 All Workers Summary")
            if st.button("📈 Generate All Workers Report", key="all_workers"):
                with st.spinner("Generating all workers summary..."):
                    try:
                        all_summary = st.session_state.report_generator.generate_all_workers_summary(report_days)
                        
                        # Create summary table
                        workers_data = []
                        for worker in all_summary['workers']:
                            workers_data.append({
                                'Worker ID': worker['worker_id'],
                                'Compliance Rate': f"{worker['compliance_rate']:.1f}%",
                                'Total Frames': worker['total_frames'],
                                'Violations': worker['violations_count'],
                                'Sessions': worker['total_sessions']
                            })
                        
                        if workers_data:
                            workers_df = pd.DataFrame(workers_data)
                            st.dataframe(workers_df, use_container_width=True)
                            
                            # Download all workers summary
                            summary_json = json.dumps(all_summary, indent=2, default=str)
                            st.download_button(
                                label="📥 Download All Workers Summary",
                                data=summary_json,
                                file_name=f"all_workers_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                mime="application/json"
                            )
                        else:
                            st.info("No worker data available")
                            
                    except Exception as e:
                        st.error(f"Error generating all workers summary: {e}")
        
        else:
            st.info("No worker data available. Start the live detection to collect worker data.")
    
    with tab5:
        st.header("⚙️ Settings")
        
        st.subheader("🔧 Compliance Rules")
        for role, rules in COMPLIANCE_RULES.items():
            with st.expander(f"Role: {role}"):
                st.write("**Required Items:**")
                for item in rules['required']:
                    st.write(f"- ✅ {item}")
                st.write("**Forbidden Items:**")
                for item in rules['forbidden']:
                    st.write(f"- ❌ {item}")
        
        st.subheader("📊 Model Information")
        st.write(f"**Model Path:** {MODEL_PATH}")
        st.write(f"**Confidence Threshold:** {MODEL_CONFIDENCE}")
        st.write(f"**Available Classes:** {len(PPE_CLASSES)}")
        
        st.subheader("📁 File Locations")
        st.write(f"**Logs Directory:** {LOGS_DIR}")
        st.write(f"**Output Directory:** {OUTPUT_DIR}")
        st.write(f"**CSV Log File:** {LOG_SETTINGS['csv_file']}")

if __name__ == "__main__":
    main()
