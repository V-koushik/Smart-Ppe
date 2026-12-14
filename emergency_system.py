"""
Emergency Integration & Auto-Alert System
"""
import cv2
import numpy as np
from ppe_detector import PPEDetector
from config import *
import os
from datetime import datetime, timedelta
import pandas as pd
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests
import time
import threading

class EmergencySystem:
    def __init__(self):
        """
        Initialize emergency alert system
        """
        self.detector = PPEDetector()
        
        # Emergency settings
        self.emergency_settings = {
            'critical_violation_threshold': 3,  # Number of violations to trigger emergency
            'emergency_cooldown': 300,  # 5 minutes cooldown between alerts
            'escalation_levels': {
                'low': {'threshold': 1, 'recipients': ['supervisor@company.com']},
                'medium': {'threshold': 2, 'recipients': ['supervisor@company.com', 'safety@company.com']},
                'high': {'threshold': 3, 'recipients': ['supervisor@company.com', 'safety@company.com', 'manager@company.com']},
                'critical': {'threshold': 5, 'recipients': ['supervisor@company.com', 'safety@company.com', 'manager@company.com', 'emergency@company.com']}
            }
        }
        
        # Alert tracking
        self.last_alert_time = {}
        self.alert_history = []
        self.active_emergencies = {}
        
        # IoT Integration settings
        self.iot_settings = {
            'enabled': True,
            'alarm_system_url': 'http://localhost:8080/alarm',
            'light_control_url': 'http://localhost:8080/lights',
            'gate_control_url': 'http://localhost:8080/gates'
        }
        
        # Communication settings
        self.communication_settings = {
            'email_enabled': True,
            'whatsapp_enabled': False,
            'sms_enabled': False,
            'siren_enabled': True,
            'email_smtp_server': 'smtp.gmail.com',
            'email_smtp_port': 587,
            'email_username': 'safety.system@company.com',
            'email_password': 'your_password_here'
        }
    
    def assess_emergency_level(self, detections, compliance_result, behavior_result=None, role_result=None):
        """
        Assess the emergency level based on multiple factors
        """
        emergency_score = 0
        violations = []
        
        # Basic PPE violations
        if not compliance_result['compliant']:
            emergency_score += len(compliance_result['missing_items']) * 2
            emergency_score += len(compliance_result['violations']) * 3
            violations.extend(compliance_result['missing_items'])
            violations.extend(compliance_result['violations'])
        
        # Behavior violations
        if behavior_result and behavior_result['violations']:
            emergency_score += len(behavior_result['violations']) * 2
            violations.extend(behavior_result['violations'])
        
        # Role-specific violations
        if role_result and role_result['all_violations']:
            emergency_score += len(role_result['all_violations'])
            violations.extend(role_result['all_violations'])
        
        # High-risk zone violations
        if role_result and 'zone_compliance' in role_result and role_result['zone_compliance']['current_zone'] in ['high_risk', 'chemical_area']:
            emergency_score += 5
        
        # Determine emergency level
        if emergency_score >= 10:
            level = 'critical'
        elif emergency_score >= 7:
            level = 'high'
        elif emergency_score >= 4:
            level = 'medium'
        elif emergency_score >= 1:
            level = 'low'
        else:
            level = 'none'
        
        return {
            'level': level,
            'score': emergency_score,
            'violations': violations,
            'timestamp': datetime.now()
        }
    
    def trigger_emergency_alert(self, emergency_assessment, location="Unknown"):
        """
        Trigger emergency alert based on assessment
        """
        level = emergency_assessment['level']
        
        if level == 'none':
            return False
        
        # Check cooldown
        current_time = datetime.now()
        if location in self.last_alert_time:
            time_since_last = (current_time - self.last_alert_time[location]).total_seconds()
            if time_since_last < self.emergency_settings['emergency_cooldown']:
                return False
        
        # Create alert message
        alert_message = self.create_alert_message(emergency_assessment, location)
        
        # Send alerts based on level
        recipients = self.emergency_settings['escalation_levels'][level]['recipients']
        
        # Email alerts
        if self.communication_settings['email_enabled']:
            self.send_email_alert(recipients, alert_message, level)
        
        # WhatsApp alerts (if configured)
        if self.communication_settings['whatsapp_enabled']:
            self.send_whatsapp_alert(recipients, alert_message)
        
        # Sound alerts
        if self.communication_settings['siren_enabled']:
            self.trigger_sound_alert(level)
        
        # IoT system alerts
        if self.iot_settings['enabled']:
            self.trigger_iot_alerts(level, location)
        
        # Log the alert
        self.log_emergency_alert(emergency_assessment, location, alert_message)
        
        # Update tracking
        self.last_alert_time[location] = current_time
        self.active_emergencies[location] = emergency_assessment
        
        return True
    
    def create_alert_message(self, emergency_assessment, location):
        """
        Create detailed alert message
        """
        level = emergency_assessment['level']
        violations = emergency_assessment['violations']
        timestamp = emergency_assessment['timestamp']
        
        message = f"""
🚨 EMERGENCY ALERT - PPE COMPLIANCE VIOLATION 🚨

Level: {level.upper()}
Location: {location}
Time: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}
Emergency Score: {emergency_assessment['score']}

VIOLATIONS DETECTED:
"""
        
        for violation in violations:
            message += f"• {violation}\n"
        
        message += f"""
IMMEDIATE ACTIONS REQUIRED:
"""
        
        if level == 'critical':
            message += """
• STOP ALL WORK IMMEDIATELY
• EVACUATE AFFECTED AREA
• CONTACT EMERGENCY SERVICES
• IMPLEMENT LOCKOUT/TAGOUT PROCEDURES
"""
        elif level == 'high':
            message += """
• STOP WORK IN AFFECTED AREA
• PROVIDE IMMEDIATE SAFETY EQUIPMENT
• ESCORT WORKERS TO SAFE ZONE
• CONDUCT SAFETY BRIEFING
"""
        elif level == 'medium':
            message += """
• INCREASE SUPERVISION
• PROVIDE MISSING PPE
• CONDUCT SAFETY REMINDER
• MONITOR CLOSELY
"""
        else:
            message += """
• PROVIDE MISSING PPE
• REMIND WORKERS OF SAFETY REQUIREMENTS
• INCREASE MONITORING
"""
        
        message += f"""
This is an automated alert from the Smart PPE Compliance System.
Please respond immediately to ensure worker safety.

System ID: {datetime.now().strftime('%Y%m%d%H%M%S')}
"""
        
        return message
    
    def send_email_alert(self, recipients, message, level):
        """
        Send email alert
        """
        try:
            msg = MIMEMultipart()
            msg['From'] = self.communication_settings['email_username']
            msg['Subject'] = f"🚨 PPE EMERGENCY ALERT - {level.upper()}"
            
            msg.attach(MIMEText(message, 'plain'))
            
            server = smtplib.SMTP(self.communication_settings['email_smtp_server'], 
                                self.communication_settings['email_smtp_port'])
            server.starttls()
            server.login(self.communication_settings['email_username'], 
                        self.communication_settings['email_password'])
            
            for recipient in recipients:
                msg['To'] = recipient
                server.send_message(msg)
                del msg['To']
            
            server.quit()
            print(f"✅ Email alert sent to {len(recipients)} recipients")
            
        except Exception as e:
            print(f"❌ Failed to send email alert: {e}")
    
    def send_whatsapp_alert(self, recipients, message):
        """
        Send WhatsApp alert (requires WhatsApp Business API)
        """
        # This would require WhatsApp Business API integration
        print("📱 WhatsApp alert functionality requires API integration")
    
    def trigger_sound_alert(self, level):
        """
        Trigger sound alert based on emergency level
        """
        try:
            if level == 'critical':
                # Critical alert - continuous beeping
                for _ in range(10):
                    print("\a")  # System beep
                    time.sleep(0.5)
            elif level == 'high':
                # High alert - rapid beeping
                for _ in range(5):
                    print("\a")
                    time.sleep(0.3)
            elif level == 'medium':
                # Medium alert - moderate beeping
                for _ in range(3):
                    print("\a")
                    time.sleep(0.5)
            else:
                # Low alert - single beep
                print("\a")
                
            print(f"🔊 Sound alert triggered for {level} level emergency")
            
        except Exception as e:
            print(f"❌ Failed to trigger sound alert: {e}")
    
    def trigger_iot_alerts(self, level, location):
        """
        Trigger IoT system alerts
        """
        try:
            if level in ['critical', 'high']:
                # Trigger alarm system
                self.send_iot_command(self.iot_settings['alarm_system_url'], {
                    'action': 'activate',
                    'level': level,
                    'location': location
                })
                
                # Flash emergency lights
                self.send_iot_command(self.iot_settings['light_control_url'], {
                    'action': 'emergency_flash',
                    'level': level,
                    'location': location
                })
            
            if level == 'critical':
                # Lock down gates/access points
                self.send_iot_command(self.iot_settings['gate_control_url'], {
                    'action': 'lockdown',
                    'location': location
                })
            
            print(f"🏭 IoT alerts triggered for {level} level emergency at {location}")
            
        except Exception as e:
            print(f"❌ Failed to trigger IoT alerts: {e}")
    
    def send_iot_command(self, url, data):
        """
        Send command to IoT system
        """
        try:
            response = requests.post(url, json=data, timeout=5)
            if response.status_code == 200:
                print(f"✅ IoT command sent successfully: {data['action']}")
            else:
                print(f"⚠️ IoT command failed: {response.status_code}")
        except Exception as e:
            print(f"❌ IoT command error: {e}")
    
    def log_emergency_alert(self, emergency_assessment, location, message):
        """
        Log emergency alert to file
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'location': location,
            'level': emergency_assessment['level'],
            'score': emergency_assessment['score'],
            'violations': emergency_assessment['violations'],
            'message': message,
            'resolved': False
        }
        
        # Save to CSV
        csv_path = LOGS_DIR / "emergency_alerts.csv"
        df = pd.DataFrame([log_entry])
        
        if os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, mode='w', header=True, index=False)
        
        # Add to alert history
        self.alert_history.append(log_entry)
        
        return log_entry
    
    def resolve_emergency(self, location, resolution_notes=""):
        """
        Mark emergency as resolved
        """
        if location in self.active_emergencies:
            # Update log
            csv_path = LOGS_DIR / "emergency_alerts.csv"
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                df.loc[df['location'] == location, 'resolved'] = True
                df.loc[df['location'] == location, 'resolution_time'] = datetime.now().isoformat()
                df.loc[df['location'] == location, 'resolution_notes'] = resolution_notes
                df.to_csv(csv_path, index=False)
            
            # Remove from active emergencies
            del self.active_emergencies[location]
            
            print(f"✅ Emergency resolved at {location}")
            return True
        
        return False
    
    def get_emergency_status(self):
        """
        Get current emergency status
        """
        return {
            'active_emergencies': len(self.active_emergencies),
            'emergency_locations': list(self.active_emergencies.keys()),
            'total_alerts_today': len([a for a in self.alert_history 
                                     if datetime.fromisoformat(a['timestamp']).date() == datetime.now().date()]),
            'last_alert_time': max(self.last_alert_time.values()) if self.last_alert_time else None
        }
    
    def process_emergency_check(self, frame, detections, compliance_result, behavior_result=None, role_result=None):
        """
        Process comprehensive emergency check
        """
        # Assess emergency level
        emergency_assessment = self.assess_emergency_level(
            detections, compliance_result, behavior_result, role_result
        )
        
        # Trigger alert if necessary
        location = "Camera_001"  # This could be determined from camera position
        alert_triggered = self.trigger_emergency_alert(emergency_assessment, location)
        
        return {
            'emergency_assessment': emergency_assessment,
            'alert_triggered': alert_triggered,
            'location': location
        }

def test_emergency_system():
    """Test the emergency system"""
    system = EmergencySystem()
    
    print("🧪 Testing emergency system...")
    
    # Simulate emergency scenarios
    test_scenarios = [
        {
            'name': 'Critical Emergency',
            'compliance': {'compliant': False, 'missing_items': ['Hardhat', 'Safety Vest'], 'violations': ['NO-Mask']},
            'behavior': {'violations': ['helmet_misaligned', 'unsafe_posture']},
            'role': {'all_violations': ['unauthorized_role_in_chemical_area', 'missing_insulated_gloves']}
        },
        {
            'name': 'High Emergency',
            'compliance': {'compliant': False, 'missing_items': ['Hardhat'], 'violations': []},
            'behavior': {'violations': ['helmet_angle_incorrect']},
            'role': {'all_violations': []}
        },
        {
            'name': 'Low Emergency',
            'compliance': {'compliant': False, 'missing_items': ['Safety Vest'], 'violations': []},
            'behavior': {'violations': []},
            'role': {'all_violations': []}
        }
    ]
    
    for scenario in test_scenarios:
        print(f"\n📋 Testing scenario: {scenario['name']}")
        
        # Process emergency check
        result = system.process_emergency_check(
            None, [], scenario['compliance'], 
            scenario['behavior'], scenario['role']
        )
        
        assessment = result['emergency_assessment']
        print(f"   Emergency Level: {assessment['level'].upper()}")
        print(f"   Emergency Score: {assessment['score']}")
        print(f"   Alert Triggered: {result['alert_triggered']}")
        
        if assessment['violations']:
            print(f"   Violations: {', '.join(assessment['violations'][:3])}...")
    
    # Get emergency status
    status = system.get_emergency_status()
    print(f"\n📊 Emergency Status:")
    print(f"   Active Emergencies: {status['active_emergencies']}")
    print(f"   Total Alerts Today: {status['total_alerts_today']}")
    
    print("✅ Emergency system test completed")

if __name__ == "__main__":
    test_emergency_system()
