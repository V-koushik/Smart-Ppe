"""
Predictive & Preventive Analytics Engine
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from config import *
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class AnalyticsEngine:
    def __init__(self):
        """
        Initialize analytics engine
        """
        self.logs_dir = LOGS_DIR
        self.output_dir = OUTPUT_DIR
        
        # Analytics settings
        self.analytics_settings = {
            'trend_window_days': 7,
            'anomaly_threshold': 0.1,
            'prediction_horizon_hours': 24,
            'min_data_points': 10
        }
        
        # Load existing data
        self.compliance_data = self.load_compliance_data()
        self.condition_data = self.load_condition_data()
        self.behavior_data = self.load_behavior_data()
        self.role_data = self.load_role_data()
    
    def load_compliance_data(self):
        """Load compliance data from CSV"""
        csv_path = self.logs_dir / "compliance_log.csv"
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df
            except Exception as e:
                print(f"Error loading compliance data: {e}")
        return pd.DataFrame()
    
    def load_condition_data(self):
        """Load condition assessment data"""
        csv_path = self.logs_dir / "condition_assessment.csv"
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df
            except Exception as e:
                print(f"Error loading condition data: {e}")
        return pd.DataFrame()
    
    def load_behavior_data(self):
        """Load behavior analysis data"""
        csv_path = self.logs_dir / "behavior_analysis.csv"
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df
            except Exception as e:
                print(f"Error loading behavior data: {e}")
        return pd.DataFrame()
    
    def load_role_data(self):
        """Load role compliance data"""
        csv_path = self.logs_dir / "role_compliance.csv"
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df
            except Exception as e:
                print(f"Error loading role data: {e}")
        return pd.DataFrame()
    
    def analyze_compliance_trends(self):
        """
        Analyze compliance trends over time
        """
        if self.compliance_data.empty:
            return {"error": "No compliance data available"}
        
        # Group by hour for trend analysis
        df = self.compliance_data.copy()
        df['hour'] = df['timestamp'].dt.floor('H')
        
        hourly_stats = df.groupby('hour').agg({
            'compliant': ['count', 'sum', 'mean'],
            'score': ['mean', 'std']
        }).round(2)
        
        # Flatten column names
        hourly_stats.columns = ['total_detections', 'compliant_count', 'compliance_rate', 
                               'avg_score', 'score_std']
        hourly_stats = hourly_stats.reset_index()
        
        # Calculate trends
        if len(hourly_stats) > 1:
            compliance_trend = np.polyfit(range(len(hourly_stats)), 
                                        hourly_stats['compliance_rate'], 1)[0]
            score_trend = np.polyfit(range(len(hourly_stats)), 
                                   hourly_stats['avg_score'], 1)[0]
        else:
            compliance_trend = 0
            score_trend = 0
        
        return {
            'hourly_stats': hourly_stats.to_dict('records'),
            'compliance_trend': compliance_trend,
            'score_trend': score_trend,
            'overall_compliance_rate': df['compliant'].mean(),
            'overall_avg_score': df['score'].mean(),
            'total_detections': len(df)
        }
    
    def detect_anomalies(self):
        """
        Detect anomalies in compliance patterns
        """
        if self.compliance_data.empty:
            return {"error": "No compliance data available"}
        
        df = self.compliance_data.copy()
        
        # Prepare features for anomaly detection
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        features = ['score', 'hour', 'day_of_week', 'is_weekend']
        X = df[features].fillna(0)
        
        if len(X) < self.analytics_settings['min_data_points']:
            return {"error": "Insufficient data for anomaly detection"}
        
        # Detect anomalies using Isolation Forest
        iso_forest = IsolationForest(contamination=self.analytics_settings['anomaly_threshold'])
        anomalies = iso_forest.fit_predict(X)
        
        # Get anomaly details
        anomaly_indices = np.where(anomalies == -1)[0]
        anomaly_data = df.iloc[anomaly_indices].copy()
        
        return {
            'total_anomalies': len(anomaly_indices),
            'anomaly_rate': len(anomaly_indices) / len(df),
            'anomaly_details': anomaly_data.to_dict('records'),
            'anomaly_features': {
                'avg_score': anomaly_data['score'].mean(),
                'common_hours': anomaly_data['hour'].mode().tolist(),
                'common_days': anomaly_data['day_of_week'].mode().tolist()
            }
        }
    
    def analyze_zone_patterns(self):
        """
        Analyze compliance patterns by work zones
        """
        if self.role_data.empty:
            return {"error": "No role/zone data available"}
        
        df = self.role_data.copy()
        
        # Zone analysis
        zone_stats = df.groupby('current_zone').agg({
            'compliance_score': ['count', 'mean', 'std'],
            'overall_compliant': 'mean',
            'total_violations': 'mean'
        }).round(2)
        
        zone_stats.columns = ['detection_count', 'avg_compliance_score', 'score_std',
                             'compliance_rate', 'avg_violations']
        zone_stats = zone_stats.reset_index()
        
        # Find problematic zones
        problematic_zones = zone_stats[
            (zone_stats['compliance_rate'] < 0.8) | 
            (zone_stats['avg_violations'] > 2)
        ]
        
        return {
            'zone_stats': zone_stats.to_dict('records'),
            'problematic_zones': problematic_zones.to_dict('records'),
            'best_zone': zone_stats.loc[zone_stats['compliance_rate'].idxmax()]['current_zone'],
            'worst_zone': zone_stats.loc[zone_stats['compliance_rate'].idxmin()]['current_zone']
        }
    
    def analyze_role_performance(self):
        """
        Analyze performance by worker roles
        """
        if self.role_data.empty:
            return {"error": "No role data available"}
        
        df = self.role_data.copy()
        
        # Role analysis
        role_stats = df.groupby('role').agg({
            'compliance_score': ['count', 'mean', 'std'],
            'overall_compliant': 'mean',
            'work_duration': 'mean',
            'total_violations': 'mean'
        }).round(2)
        
        role_stats.columns = ['detection_count', 'avg_compliance_score', 'score_std',
                             'compliance_rate', 'avg_work_duration', 'avg_violations']
        role_stats = role_stats.reset_index()
        
        # Find high-risk roles
        high_risk_roles = role_stats[
            (role_stats['compliance_rate'] < 0.7) | 
            (role_stats['avg_violations'] > 3)
        ]
        
        return {
            'role_stats': role_stats.to_dict('records'),
            'high_risk_roles': high_risk_roles.to_dict('records'),
            'best_performing_role': role_stats.loc[role_stats['compliance_rate'].idxmax()]['role'],
            'needs_attention_role': role_stats.loc[role_stats['compliance_rate'].idxmin()]['role']
        }
    
    def predict_compliance_risks(self):
        """
        Predict potential compliance risks
        """
        if self.compliance_data.empty:
            return {"error": "No compliance data available"}
        
        df = self.compliance_data.copy()
        
        # Time-based features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Analyze patterns
        hourly_risk = df.groupby('hour')['compliant'].apply(lambda x: 1 - x.mean())
        daily_risk = df.groupby('day_of_week')['compliant'].apply(lambda x: 1 - x.mean())
        
        # Predict high-risk periods
        high_risk_hours = hourly_risk[hourly_risk > 0.3].index.tolist()
        high_risk_days = daily_risk[daily_risk > 0.3].index.tolist()
        
        # Predict next 24 hours risk
        current_hour = datetime.now().hour
        next_24_hours = [(current_hour + i) % 24 for i in range(24)]
        predicted_risks = [hourly_risk.get(hour, 0.1) for hour in next_24_hours]
        
        return {
            'high_risk_hours': high_risk_hours,
            'high_risk_days': high_risk_days,
            'predicted_24h_risks': predicted_risks,
            'avg_predicted_risk': np.mean(predicted_risks),
            'peak_risk_hour': next_24_hours[np.argmax(predicted_risks)]
        }
    
    def generate_insights(self):
        """
        Generate actionable insights from all data
        """
        insights = []
        
        # Compliance trends
        trends = self.analyze_compliance_trends()
        if 'error' not in trends:
            if trends['compliance_trend'] < -0.01:
                insights.append({
                    'type': 'trend',
                    'severity': 'high',
                    'message': 'Compliance rate is declining. Immediate attention required.',
                    'action': 'Review safety protocols and provide additional training.'
                })
            elif trends['compliance_trend'] < -0.005:
                insights.append({
                    'type': 'trend',
                    'severity': 'medium',
                    'message': 'Compliance rate is slightly declining.',
                    'action': 'Monitor closely and consider refresher training.'
                })
        
        # Zone analysis
        zones = self.analyze_zone_patterns()
        if 'error' not in zones and zones['problematic_zones']:
            for zone in zones['problematic_zones']:
                insights.append({
                    'type': 'zone',
                    'severity': 'high',
                    'message': f"Zone '{zone['current_zone']}' has low compliance rate ({zone['compliance_rate']:.1%}).",
                    'action': 'Increase supervision and review zone-specific safety requirements.'
                })
        
        # Role analysis
        roles = self.analyze_role_performance()
        if 'error' not in roles and roles['high_risk_roles']:
            for role in roles['high_risk_roles']:
                insights.append({
                    'type': 'role',
                    'severity': 'medium',
                    'message': f"Role '{role['role']}' shows concerning compliance patterns.",
                    'action': 'Provide role-specific training and equipment review.'
                })
        
        # Anomaly detection
        anomalies = self.detect_anomalies()
        if 'error' not in anomalies and anomalies['anomaly_rate'] > 0.1:
            insights.append({
                'type': 'anomaly',
                'severity': 'high',
                'message': f"High anomaly rate detected ({anomalies['anomaly_rate']:.1%}).",
                'action': 'Investigate unusual patterns and potential system issues.'
            })
        
        return insights
    
    def create_analytics_report(self):
        """
        Create comprehensive analytics report
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'data_summary': {
                'compliance_records': len(self.compliance_data),
                'condition_records': len(self.condition_data),
                'behavior_records': len(self.behavior_data),
                'role_records': len(self.role_data)
            },
            'compliance_trends': self.analyze_compliance_trends(),
            'zone_analysis': self.analyze_zone_patterns(),
            'role_analysis': self.analyze_role_performance(),
            'anomaly_detection': self.detect_anomalies(),
            'risk_prediction': self.predict_compliance_risks(),
            'insights': self.generate_insights()
        }
        
        return report
    
    def save_analytics_report(self, report):
        """
        Save analytics report to file
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = self.output_dir / f"analytics_report_{timestamp}.json"
        
        import json
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        return report_path
    
    def create_visualizations(self):
        """
        Create visualization charts
        """
        if self.compliance_data.empty:
            return {"error": "No data available for visualization"}
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('PPE Compliance Analytics Dashboard', fontsize=16)
        
        # 1. Compliance trend over time
        df = self.compliance_data.copy()
        df['hour'] = df['timestamp'].dt.floor('H')
        hourly_compliance = df.groupby('hour')['compliant'].mean()
        
        axes[0, 0].plot(hourly_compliance.index, hourly_compliance.values, marker='o')
        axes[0, 0].set_title('Compliance Rate Over Time')
        axes[0, 0].set_ylabel('Compliance Rate')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Compliance by hour of day
        df['hour_of_day'] = df['timestamp'].dt.hour
        hourly_stats = df.groupby('hour_of_day')['compliant'].mean()
        
        axes[0, 1].bar(hourly_stats.index, hourly_stats.values)
        axes[0, 1].set_title('Compliance Rate by Hour of Day')
        axes[0, 1].set_xlabel('Hour')
        axes[0, 1].set_ylabel('Compliance Rate')
        
        # 3. Score distribution
        axes[1, 0].hist(df['score'], bins=20, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Compliance Score Distribution')
        axes[1, 0].set_xlabel('Compliance Score')
        axes[1, 0].set_ylabel('Frequency')
        
        # 4. Violation types (if available)
        if 'missing_items' in df.columns:
            try:
                missing_items = df['missing_items'].astype(str).str.split(', ').explode()
                missing_items = missing_items[missing_items != '']
                if not missing_items.empty:
                    violation_counts = missing_items.value_counts().head(10)
                    axes[1, 1].barh(range(len(violation_counts)), violation_counts.values)
                    axes[1, 1].set_yticks(range(len(violation_counts)))
                    axes[1, 1].set_yticklabels(violation_counts.index)
                    axes[1, 1].set_title('Most Common Missing PPE Items')
                    axes[1, 1].set_xlabel('Count')
            except:
                axes[1, 1].text(0.5, 0.5, 'No violation data available', 
                               ha='center', va='center', transform=axes[1, 1].transAxes)
                axes[1, 1].set_title('Violation Analysis')
        
        plt.tight_layout()
        
        # Save the plot
        plot_path = self.output_dir / f"analytics_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return plot_path

def test_analytics_engine():
    """Test the analytics engine"""
    engine = AnalyticsEngine()
    
    print("🧪 Testing analytics engine...")
    
    # Create analytics report
    report = engine.create_analytics_report()
    
    print(f"✅ Analytics report generated")
    print(f"   Data summary: {report['data_summary']}")
    
    # Save report
    report_path = engine.save_analytics_report(report)
    print(f"💾 Analytics report saved to {report_path}")
    
    # Generate insights
    insights = report['insights']
    if insights:
        print(f"📊 Generated {len(insights)} insights:")
        for i, insight in enumerate(insights, 1):
            print(f"   {i}. [{insight['severity'].upper()}] {insight['message']}")
            print(f"      Action: {insight['action']}")
    else:
        print("📊 No significant insights generated")
    
    # Create visualizations
    try:
        plot_path = engine.create_visualizations()
        if 'error' not in plot_path:
            print(f"📈 Analytics dashboard saved to {plot_path}")
        else:
            print(f"📈 {plot_path['error']}")
    except Exception as e:
        print(f"📈 Error creating visualizations: {e}")

if __name__ == "__main__":
    test_analytics_engine()
