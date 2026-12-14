"""
Worker Report Generation Module
Generates detailed reports for individual workers
"""
import pandas as pd
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from config import *
import base64
from io import BytesIO

class WorkerReportGenerator:
    def __init__(self):
        self.logs_dir = LOGS_DIR
        self.output_dir = OUTPUT_DIR
        self.output_dir.mkdir(exist_ok=True)
    
    def load_worker_data(self, worker_id=None, days=30):
        """Load worker data from logs"""
        try:
            # Load compliance data
            compliance_file = self.logs_dir / "compliance_log.csv"
            if compliance_file.exists():
                # Try reading with header; if missing, assign expected columns
                df = pd.read_csv(compliance_file)
                if 'timestamp' not in df.columns:
                    expected_cols = [
                        'timestamp', 'compliant', 'score', 'missing_items',
                        'violations', 'detected_items', 'num_detections', 'frame_path'
                    ]
                    df = pd.read_csv(compliance_file, header=None, names=expected_cols)
                # Coerce types
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
                if 'compliant' in df.columns:
                    df['compliant'] = df['compliant'].astype(str).str.strip().str.lower().map({'true': True, 'false': False})
                if 'score' in df.columns:
                    df['score'] = pd.to_numeric(df['score'], errors='coerce').fillna(0)
                
                # Filter by worker if specified
                if worker_id and 'worker_id' in df.columns:
                    df = df[df['worker_id'] == worker_id]
                
                # Filter by date range
                cutoff_date = datetime.now() - timedelta(days=days)
                df = df[df['timestamp'] >= cutoff_date]
                
                return df
            else:
                return pd.DataFrame()
        except Exception as e:
            print(f"Error loading worker data: {e}")
            return pd.DataFrame()
    
    def generate_worker_summary(self, worker_id, days=30):
        """Generate worker summary statistics"""
        df = self.load_worker_data(worker_id, days)
        
        if df.empty:
            return {
                'worker_id': worker_id,
                'total_sessions': 0,
                'total_frames': 0,
                'compliance_rate': 0,
                'avg_score': 0,
                'violations_count': 0,
                'missing_items': {},
                'violations': {},
                'daily_performance': [],
                'role_performance': {},
                'trends': {}
            }
        
        # Calculate summary statistics
        total_sessions = df['session_id'].nunique() if 'session_id' in df.columns else 1
        total_frames = len(df)
        compliance_rate = (df['compliant'].sum() / total_frames * 100) if total_frames > 0 else 0
        avg_score = df['score'].mean() if 'score' in df.columns else 0
        violations_count = len(df[df['compliant'] == False])
        
        # Helper to parse comma-separated fields into lists
        def parse_list_field(value):
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return []
            if isinstance(value, list):
                return value
            # Expect comma-separated string
            return [item.strip() for item in str(value).split(',') if item and item.strip()]

        # Missing items analysis
        missing_items = {}
        if 'missing_items' in df.columns:
            for items_str in df['missing_items']:
                items = parse_list_field(items_str)
                for item in items:
                    missing_items[item] = missing_items.get(item, 0) + 1
        
        # Violations analysis
        violations = {}
        if 'violations' in df.columns:
            for violations_str in df['violations']:
                vlist = parse_list_field(violations_str)
                for violation in vlist:
                    violations[violation] = violations.get(violation, 0) + 1
        
        # Daily performance
        daily_performance = []
        if 'timestamp' in df.columns:
            # Use named aggregation to avoid duplicate 'timestamp' insertion on reset_index
            daily_stats = (
                df.groupby(df['timestamp'].dt.date)
                  .agg(compliance_rate=('compliant', 'mean'),
                       avg_score=('score', 'mean'),
                       frame_count=('timestamp', 'count'))
                  .reset_index(names='date')
            )
            daily_performance = daily_stats.to_dict('records')
        
        # Role performance
        role_performance = {}
        if 'worker_role' in df.columns:
            # Use named aggregation to avoid column name collisions
            role_stats = (
                df.groupby('worker_role')
                  .agg(compliance_rate=('compliant', 'mean'),
                       avg_score=('score', 'mean'),
                       frame_count=('timestamp', 'count'))
                  .reset_index(names='role')
            )
            role_performance = role_stats.to_dict('records')
        
        # Trends
        trends = {}
        if len(daily_performance) > 1:
            recent_week = daily_performance[-7:] if len(daily_performance) >= 7 else daily_performance
            trends['recent_compliance'] = sum(day['compliance_rate'] for day in recent_week) / len(recent_week)
            trends['improvement'] = daily_performance[-1]['compliance_rate'] - daily_performance[0]['compliance_rate'] if len(daily_performance) > 1 else 0
        
        # Streaks (daily): a day is "good" if compliance_rate >= 90%
        best_streak = 0
        current_streak = 0
        for day in sorted(daily_performance, key=lambda d: d['date']):
            if day['compliance_rate'] >= 90:
                current_streak += 1
                best_streak = max(best_streak, current_streak)
            else:
                current_streak = 0
        trends['best_streak_days'] = best_streak
        trends['current_streak_days'] = current_streak
        
        return {
            'worker_id': worker_id,
            'total_sessions': total_sessions,
            'total_frames': total_frames,
            'compliance_rate': compliance_rate,
            'avg_score': avg_score,
            'violations_count': violations_count,
            'missing_items': missing_items,
            'violations': violations,
            'daily_performance': daily_performance,
            'role_performance': role_performance,
            'trends': trends,
            'report_period': f"Last {days} days",
            'generated_at': datetime.now().isoformat()
        }

    def create_time_heatmap(self, worker_id=None, days=30):
        """Create a heatmap of compliance by weekday vs hour"""
        df = self.load_worker_data(worker_id, days)
        if df.empty or 'timestamp' not in df.columns:
            return None
        tmp = df.copy()
        tmp['weekday'] = tmp['timestamp'].dt.day_name()
        tmp['hour'] = tmp['timestamp'].dt.hour
        pivot = tmp.pivot_table(index='weekday', columns='hour', values='compliant', aggfunc='mean').reindex(
            index=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        )
        plt.figure(figsize=(14, 5))
        sns.heatmap(pivot * 100, annot=False, cmap='YlGnBu', vmin=0, vmax=100)
        plt.title('Compliance Heatmap (% by Weekday x Hour)')
        plt.xlabel('Hour of Day')
        plt.ylabel('Weekday')
        plt.tight_layout()
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        return image_base64
    
    def create_compliance_chart(self, worker_id, days=30):
        """Create compliance trend chart for worker"""
        df = self.load_worker_data(worker_id, days)
        
        if df.empty:
            return None
        
        plt.figure(figsize=(12, 6))
        
        # Daily compliance rate
        daily_stats = df.groupby(df['timestamp'].dt.date).agg({
            'compliant': 'mean',
            'score': 'mean'
        }).reset_index()
        
        plt.subplot(1, 2, 1)
        plt.plot(daily_stats['timestamp'], daily_stats['compliant'] * 100, marker='o', linewidth=2)
        plt.title(f'Daily Compliance Rate - {worker_id}')
        plt.xlabel('Date')
        plt.ylabel('Compliance Rate (%)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Daily score
        plt.subplot(1, 2, 2)
        plt.plot(daily_stats['timestamp'], daily_stats['score'], marker='s', color='green', linewidth=2)
        plt.title(f'Daily Score - {worker_id}')
        plt.xlabel('Date')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save to bytes
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        return image_base64
    
    def create_violations_chart(self, worker_id, days=30):
        """Create violations analysis chart"""
        summary = self.generate_worker_summary(worker_id, days)
        
        if not summary['missing_items'] and not summary['violations']:
            return None
        
        plt.figure(figsize=(12, 6))
        
        # Missing items
        if summary['missing_items']:
            plt.subplot(1, 2, 1)
            items = list(summary['missing_items'].keys())
            counts = list(summary['missing_items'].values())
            plt.bar(items, counts, color='orange', alpha=0.7)
            plt.title(f'Missing PPE Items - {worker_id}')
            plt.xlabel('PPE Items')
            plt.ylabel('Count')
            plt.xticks(rotation=45)
        
        # Violations
        if summary['violations']:
            plt.subplot(1, 2, 2)
            violations = list(summary['violations'].keys())
            counts = list(summary['violations'].values())
            plt.bar(violations, counts, color='red', alpha=0.7)
            plt.title(f'Violations - {worker_id}')
            plt.xlabel('Violation Types')
            plt.ylabel('Count')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        # Save to bytes
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        return image_base64
    
    def generate_html_report(self, worker_id, days=30):
        """Generate HTML report for worker"""
        summary = self.generate_worker_summary(worker_id, days)
        compliance_chart = self.create_compliance_chart(worker_id, days)
        violations_chart = self.create_violations_chart(worker_id, days)
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Worker Report - {worker_id}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .metric {{ display: inline-block; margin: 10px; padding: 15px; background-color: #e8f4f8; border-radius: 5px; }}
                .chart {{ text-align: center; margin: 20px 0; }}
                .violations {{ background-color: #ffe6e6; padding: 15px; border-radius: 5px; }}
                .improvements {{ background-color: #e6ffe6; padding: 15px; border-radius: 5px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🛡️ Worker Safety Report</h1>
                <h2>Worker ID: {worker_id}</h2>
                <p>Report Period: {summary['report_period']}</p>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="section">
                <h3>📊 Key Metrics</h3>
                <div class="metric">
                    <strong>Total Sessions:</strong><br>
                    {summary['total_sessions']}
                </div>
                <div class="metric">
                    <strong>Total Frames:</strong><br>
                    {summary['total_frames']}
                </div>
                <div class="metric">
                    <strong>Compliance Rate:</strong><br>
                    {summary['compliance_rate']:.1f}%
                </div>
                <div class="metric">
                    <strong>Average Score:</strong><br>
                    {summary['avg_score']:.1f}
                </div>
                <div class="metric">
                    <strong>Violations:</strong><br>
                    {summary['violations_count']}
                </div>
            </div>
        """
        
        # Add compliance chart
        if compliance_chart:
            html_content += f"""
            <div class="section">
                <h3>📈 Compliance Trends</h3>
                <div class="chart">
                    <img src="data:image/png;base64,{compliance_chart}" style="max-width: 100%;">
                </div>
            </div>
            """
        
        # Add violations chart
        if violations_chart:
            html_content += f"""
            <div class="section">
                <h3>⚠️ Violations Analysis</h3>
                <div class="chart">
                    <img src="data:image/png;base64,{violations_chart}" style="max-width: 100%;">
                </div>
            </div>
            """
        
        # Add missing items
        if summary['missing_items']:
            html_content += f"""
            <div class="section violations">
                <h3>🚨 Missing PPE Items</h3>
                <ul>
            """
            for item, count in sorted(summary['missing_items'].items(), key=lambda x: x[1], reverse=True):
                html_content += f"<li><strong>{item}:</strong> {count} times</li>"
            html_content += "</ul></div>"
        
        # Add violations
        if summary['violations']:
            html_content += f"""
            <div class="section violations">
                <h3>🚨 Safety Violations</h3>
                <ul>
            """
            for violation, count in sorted(summary['violations'].items(), key=lambda x: x[1], reverse=True):
                html_content += f"<li><strong>{violation}:</strong> {count} times</li>"
            html_content += "</ul></div>"
        
        # Add daily performance table
        if summary['daily_performance']:
            html_content += f"""
            <div class="section">
                <h3>📅 Daily Performance</h3>
                <table>
                    <tr>
                        <th>Date</th>
                        <th>Compliance Rate</th>
                        <th>Average Score</th>
                        <th>Frame Count</th>
                    </tr>
            """
            for day in summary['daily_performance']:
                html_content += f"""
                    <tr>
                        <td>{day['date']}</td>
                        <td>{day['compliance_rate']:.1f}%</td>
                        <td>{day['avg_score']:.1f}</td>
                        <td>{day['frame_count']}</td>
                    </tr>
                """
            html_content += "</table></div>"
        
        # Add recommendations
        html_content += f"""
            <div class="section improvements">
                <h3>💡 Recommendations</h3>
                <ul>
        """
        
        if summary['compliance_rate'] < 90:
            html_content += "<li><strong>Improve overall compliance:</strong> Focus on consistent PPE usage</li>"
        
        if summary['missing_items']:
            most_missing = max(summary['missing_items'].items(), key=lambda x: x[1])
            html_content += f"<li><strong>Address missing {most_missing[0]}:</strong> Most frequently missing item</li>"
        
        if summary['violations']:
            most_violation = max(summary['violations'].items(), key=lambda x: x[1])
            html_content += f"<li><strong>Reduce {most_violation[0]} violations:</strong> Most common violation type</li>"
        
        if summary['trends'].get('improvement', 0) < 0:
            html_content += "<li><strong>Performance declining:</strong> Review safety protocols and training</li>"
        elif summary['trends'].get('improvement', 0) > 0:
            html_content += "<li><strong>Performance improving:</strong> Keep up the good work!</li>"
        
        html_content += """
                </ul>
            </div>
        </body>
        </html>
        """
        
        return html_content
    
    def save_worker_report(self, worker_id, days=30, format='html'):
        """Save worker report to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == 'html':
            content = self.generate_html_report(worker_id, days)
            filename = f"worker_report_{worker_id}_{timestamp}.html"
            filepath = self.output_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return filepath
        
        elif format == 'json':
            summary = self.generate_worker_summary(worker_id, days)
            filename = f"worker_report_{worker_id}_{timestamp}.json"
            filepath = self.output_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, default=str)
            
            return filepath
        
        return None
    
    def get_available_workers(self):
        """Get list of available workers from logs"""
        try:
            compliance_file = self.logs_dir / "compliance_log.csv"
            if compliance_file.exists():
                df = pd.read_csv(compliance_file)
                # If logs have no header, re-read with expected columns
                if 'timestamp' not in df.columns:
                    expected_cols = [
                        'timestamp', 'compliant', 'score', 'missing_items',
                        'violations', 'detected_items', 'num_detections', 'frame_path'
                    ]
                    df = pd.read_csv(compliance_file, header=None, names=expected_cols)
                if 'worker_id' in df.columns and not df['worker_id'].isna().all():
                    return sorted([w for w in df['worker_id'].dropna().unique().tolist()])
                # Fallback: provide an "All data" option if there is any data
                if not df.empty:
                    return ["All data"]
            return []
        except Exception as e:
            print(f"Error getting available workers: {e}")
            return []
    
    def generate_all_workers_summary(self, days=30):
        """Generate summary for all workers"""
        workers = self.get_available_workers()
        summary = {
            'total_workers': len(workers),
            'report_period': f"Last {days} days",
            'generated_at': datetime.now().isoformat(),
            'workers': []
        }
        
        for worker_id in workers:
            worker_summary = self.generate_worker_summary(worker_id, days)
            summary['workers'].append(worker_summary)
        
        return summary
