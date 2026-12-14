"""
Role/Task-Specific Compliance Management
"""
import cv2
import numpy as np
from ppe_detector import PPEDetector
from config import *
import os
from datetime import datetime
import pandas as pd
import json

class RoleManager:
    def __init__(self):
        """
        Initialize role-specific compliance management
        """
        self.detector = PPEDetector()
        
        # Extended role definitions with specific requirements
        self.role_definitions = {
            "welder": {
                "required_ppe": ["Hardhat", "Safety Vest", "Mask"],
                "forbidden_ppe": ["NO-Hardhat", "NO-Safety Vest", "NO-Mask"],
                "additional_requirements": {
                    "welding_mask": True,
                    "fire_resistant_clothing": True,
                    "leather_gloves": True
                },
                "risk_level": "high",
                "zones": ["welding_area", "hot_work_zone"],
                "time_restrictions": {
                    "max_continuous_work": 120,  # minutes
                    "mandatory_breaks": 15  # minutes
                }
            },
            "electrician": {
                "required_ppe": ["Hardhat", "Safety Vest"],
                "forbidden_ppe": ["NO-Hardhat", "NO-Safety Vest"],
                "additional_requirements": {
                    "insulated_gloves": True,
                    "voltage_rated_helmet": True,
                    "non_conductive_footwear": True
                },
                "risk_level": "high",
                "zones": ["electrical_room", "power_distribution"],
                "time_restrictions": {
                    "max_continuous_work": 90,
                    "mandatory_breaks": 10
                }
            },
            "crane_operator": {
                "required_ppe": ["Hardhat", "Safety Vest"],
                "forbidden_ppe": ["NO-Hardhat", "NO-Safety Vest"],
                "additional_requirements": {
                    "high_visibility_clothing": True,
                    "safety_harness": True,
                    "communication_device": True
                },
                "risk_level": "medium",
                "zones": ["crane_cab", "lifting_area"],
                "time_restrictions": {
                    "max_continuous_work": 180,
                    "mandatory_breaks": 20
                }
            },
            "scaffolder": {
                "required_ppe": ["Hardhat", "Safety Vest"],
                "forbidden_ppe": ["NO-Hardhat", "NO-Safety Vest"],
                "additional_requirements": {
                    "fall_protection": True,
                    "tool_lanyards": True,
                    "safety_harness": True
                },
                "risk_level": "high",
                "zones": ["scaffolding_area", "height_work"],
                "time_restrictions": {
                    "max_continuous_work": 120,
                    "mandatory_breaks": 15
                }
            },
            "general_worker": {
                "required_ppe": ["Hardhat", "Safety Vest"],
                "forbidden_ppe": ["NO-Hardhat", "NO-Safety Vest"],
                "additional_requirements": {},
                "risk_level": "medium",
                "zones": ["general_work_area"],
                "time_restrictions": {
                    "max_continuous_work": 240,
                    "mandatory_breaks": 30
                }
            },
            "supervisor": {
                "required_ppe": ["Hardhat", "Safety Vest"],
                "forbidden_ppe": ["NO-Hardhat", "NO-Safety Vest"],
                "additional_requirements": {
                    "identification_badge": True,
                    "communication_device": True
                },
                "risk_level": "low",
                "zones": ["all_areas"],
                "time_restrictions": {
                    "max_continuous_work": 480,
                    "mandatory_breaks": 60
                }
            }
        }
        
        # Worker tracking
        self.worker_sessions = {}
        self.role_assignments = {}
        
        # Zone definitions
        self.work_zones = {
            "welding_area": {
                "coordinates": [(100, 100, 300, 300)],
                "required_role": "welder",
                "safety_level": "high",
                "additional_ppe": ["welding_mask", "fire_resistant_clothing"]
            },
            "electrical_room": {
                "coordinates": [(400, 100, 600, 300)],
                "required_role": "electrician",
                "safety_level": "high",
                "additional_ppe": ["insulated_gloves", "voltage_rated_helmet"]
            },
            "crane_cab": {
                "coordinates": [(100, 400, 300, 600)],
                "required_role": "crane_operator",
                "safety_level": "medium",
                "additional_ppe": ["safety_harness", "communication_device"]
            },
            "scaffolding_area": {
                "coordinates": [(400, 400, 600, 600)],
                "required_role": "scaffolder",
                "safety_level": "high",
                "additional_ppe": ["fall_protection", "safety_harness"]
            },
            "general_work_area": {
                "coordinates": [(0, 0, 800, 800)],
                "required_role": "general_worker",
                "safety_level": "medium",
                "additional_ppe": []
            }
        }
    
    def assign_worker_role(self, worker_id, role, start_time=None):
        """
        Assign a role to a worker
        """
        if start_time is None:
            start_time = datetime.now()
        
        self.role_assignments[worker_id] = {
            "role": role,
            "start_time": start_time,
            "current_zone": None,
            "work_duration": 0,
            "break_duration": 0,
            "violations": []
        }
        
        print(f"✅ Worker {worker_id} assigned role: {role}")
    
    def get_worker_role(self, worker_id):
        """
        Get the assigned role for a worker
        """
        return self.role_assignments.get(worker_id, {}).get("role", "general_worker")
    
    def detect_worker_zone(self, person_bbox):
        """
        Detect which work zone a person is in based on their position
        """
        person_center = self.get_bbox_center(person_bbox)
        
        for zone_name, zone_info in self.work_zones.items():
            for zone_coords in zone_info["coordinates"]:
                if self.is_point_in_bbox(person_center, zone_coords):
                    return zone_name
        
        return "general_work_area"
    
    def check_role_zone_compliance(self, worker_id, person_bbox, detections):
        """
        Check if worker's role is appropriate for their current zone
        """
        worker_role = self.get_worker_role(worker_id)
        current_zone = self.detect_worker_zone(person_bbox)
        
        zone_info = self.work_zones.get(current_zone, {})
        required_role = zone_info.get("required_role", "general_worker")
        
        violations = []
        
        # Check if worker has appropriate role for zone
        if worker_role != required_role and required_role != "general_worker":
            violations.append(f"unauthorized_role_in_{current_zone}")
        
        # Check additional PPE requirements for zone
        additional_ppe_required = zone_info.get("additional_ppe", [])
        detected_classes = [det['class'] for det in detections]
        
        for required_item in additional_ppe_required:
            if required_item not in detected_classes:
                violations.append(f"missing_{required_item}_in_{current_zone}")
        
        return {
            "current_zone": current_zone,
            "required_role": required_role,
            "worker_role": worker_role,
            "zone_compliant": len(violations) == 0,
            "violations": violations
        }
    
    def check_time_compliance(self, worker_id):
        """
        Check if worker is following time restrictions for their role
        """
        if worker_id not in self.role_assignments:
            return {"time_compliant": True, "violations": []}
        
        worker_info = self.role_assignments[worker_id]
        role = worker_info["role"]
        start_time = worker_info["start_time"]
        
        if role not in self.role_definitions:
            return {"time_compliant": True, "violations": []}
        
        role_def = self.role_definitions[role]
        time_restrictions = role_def.get("time_restrictions", {})
        
        current_time = datetime.now()
        work_duration = (current_time - start_time).total_seconds() / 60  # minutes
        
        max_work_time = time_restrictions.get("max_continuous_work", 240)
        mandatory_break = time_restrictions.get("mandatory_breaks", 30)
        
        violations = []
        
        if work_duration > max_work_time:
            violations.append(f"exceeded_max_work_time_{max_work_time}min")
        
        # Check if worker needs a break
        if work_duration > (max_work_time - mandatory_break):
            violations.append(f"mandatory_break_required_{mandatory_break}min")
        
        return {
            "work_duration": work_duration,
            "max_work_time": max_work_time,
            "mandatory_break": mandatory_break,
            "time_compliant": len(violations) == 0,
            "violations": violations
        }
    
    def get_role_specific_requirements(self, role):
        """
        Get specific requirements for a role
        """
        return self.role_definitions.get(role, self.role_definitions["general_worker"])
    
    def check_comprehensive_compliance(self, worker_id, person_bbox, detections):
        """
        Perform comprehensive compliance check for a worker
        """
        worker_role = self.get_worker_role(worker_id)
        role_def = self.get_role_specific_requirements(worker_role)
        
        # Basic PPE compliance
        detected_classes = [det['class'] for det in detections]
        required_ppe = role_def["required_ppe"]
        forbidden_ppe = role_def["forbidden_ppe"]
        
        missing_ppe = [item for item in required_ppe if item not in detected_classes]
        violations_ppe = [item for item in forbidden_ppe if item in detected_classes]
        
        # Zone compliance
        zone_compliance = self.check_role_zone_compliance(worker_id, person_bbox, detections)
        
        # Time compliance
        time_compliance = self.check_time_compliance(worker_id)
        
        # Additional requirements (would need specialized detection)
        additional_violations = []
        additional_requirements = role_def.get("additional_requirements", {})
        
        for requirement, required in additional_requirements.items():
            if required and requirement not in detected_classes:
                additional_violations.append(f"missing_{requirement}")
        
        # Calculate overall compliance score
        total_checks = len(required_ppe) + len(forbidden_ppe) + len(additional_requirements)
        violations = len(missing_ppe) + len(violations_ppe) + len(additional_violations)
        violations += len(zone_compliance["violations"]) + len(time_compliance["violations"])
        
        compliance_score = max(0, (total_checks - violations) / total_checks * 100) if total_checks > 0 else 100
        
        return {
            "worker_id": worker_id,
            "role": worker_role,
            "compliance_score": compliance_score,
            "overall_compliant": compliance_score >= 80,
            "ppe_compliance": {
                "missing_items": missing_ppe,
                "violations": violations_ppe,
                "additional_violations": additional_violations
            },
            "zone_compliance": zone_compliance,
            "time_compliance": time_compliance,
            "risk_level": role_def.get("risk_level", "medium"),
            "all_violations": missing_ppe + violations_ppe + additional_violations + 
                            zone_compliance["violations"] + time_compliance["violations"]
        }
    
    def draw_role_compliance_info(self, frame, compliance_result, person_bbox):
        """
        Draw role-specific compliance information on frame
        """
        annotated_frame = frame.copy()
        
        # Draw person bounding box with role info
        x1, y1, x2, y2 = person_bbox
        color = (0, 255, 0) if compliance_result["overall_compliant"] else (0, 0, 255)
        
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        
        # Role and compliance info
        role_text = f"Role: {compliance_result['role'].upper()}"
        score_text = f"Score: {compliance_result['compliance_score']:.1f}%"
        risk_text = f"Risk: {compliance_result['risk_level'].upper()}"
        
        # Background for text
        text_bg_height = 80
        cv2.rectangle(annotated_frame, (x1, y1 - text_bg_height), (x2, y1), (0, 0, 0), -1)
        cv2.rectangle(annotated_frame, (x1, y1 - text_bg_height), (x2, y1), color, 2)
        
        # Draw text
        cv2.putText(annotated_frame, role_text, (x1 + 5, y1 - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(annotated_frame, score_text, (x1 + 5, y1 - 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(annotated_frame, risk_text, (x1 + 5, y1 - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw zone info
        zone_info = compliance_result["zone_compliance"]
        zone_text = f"Zone: {zone_info['current_zone']}"
        cv2.putText(annotated_frame, zone_text, (x1 + 5, y2 + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Draw violations if any
        if compliance_result["all_violations"]:
            violation_text = f"Violations: {len(compliance_result['all_violations'])}"
            cv2.putText(annotated_frame, violation_text, (x1 + 5, y2 + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        return annotated_frame
    
    def get_bbox_center(self, bbox):
        """Get center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def is_point_in_bbox(self, point, bbox):
        """Check if point is inside bounding box"""
        x, y = point
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def log_role_compliance(self, compliance_result, frame_path=None):
        """
        Log role-specific compliance results
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'frame_path': frame_path or 'realtime',
            'worker_id': compliance_result['worker_id'],
            'role': compliance_result['role'],
            'compliance_score': compliance_result['compliance_score'],
            'overall_compliant': compliance_result['overall_compliant'],
            'risk_level': compliance_result['risk_level'],
            'current_zone': compliance_result['zone_compliance']['current_zone'],
            'zone_compliant': compliance_result['zone_compliance']['zone_compliant'],
            'time_compliant': compliance_result['time_compliance']['time_compliant'],
            'work_duration': compliance_result['time_compliance']['work_duration'],
            'missing_ppe': ', '.join(compliance_result['ppe_compliance']['missing_items']),
            'ppe_violations': ', '.join(compliance_result['ppe_compliance']['violations']),
            'zone_violations': ', '.join(compliance_result['zone_compliance']['violations']),
            'time_violations': ', '.join(compliance_result['time_compliance']['violations']),
            'total_violations': len(compliance_result['all_violations'])
        }
        
        # Save to CSV
        csv_path = LOGS_DIR / "role_compliance.csv"
        df = pd.DataFrame([log_entry])
        
        if os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, mode='w', header=True, index=False)
        
        return log_entry

def test_role_manager():
    """Test the role management system"""
    manager = RoleManager()
    
    # Assign some test roles
    manager.assign_worker_role("worker_001", "welder")
    manager.assign_worker_role("worker_002", "electrician")
    manager.assign_worker_role("worker_003", "general_worker")
    
    # Test with the same image used for basic detection
    test_image_path = "archive (1)/runs/detect/predict/-2297-_png_jpg.rf.9fff3740d864fbec9cda50d783ad805e.jpg"
    
    if os.path.exists(test_image_path):
        print("🧪 Testing role management system...")
        frame = cv2.imread(test_image_path)
        
        if frame is not None:
            # Detect PPE items
            detections = manager.detector.detect_ppe(frame)
            
            # Find person detections
            person_detections = [d for d in detections if d['class'] == 'Person']
            
            if person_detections:
                # Test with first person
                person = person_detections[0]
                worker_id = "worker_001"  # Test with welder
                
                # Check comprehensive compliance
                compliance_result = manager.check_comprehensive_compliance(
                    worker_id, person['bbox'], detections
                )
                
                print(f"✅ Role compliance check completed")
                print(f"   Worker: {compliance_result['worker_id']}")
                print(f"   Role: {compliance_result['role']}")
                print(f"   Compliance Score: {compliance_result['compliance_score']:.1f}%")
                print(f"   Overall Compliant: {compliance_result['overall_compliant']}")
                print(f"   Risk Level: {compliance_result['risk_level']}")
                print(f"   Current Zone: {compliance_result['zone_compliance']['current_zone']}")
                print(f"   Work Duration: {compliance_result['time_compliance']['work_duration']:.1f} min")
                
                if compliance_result['all_violations']:
                    print("   Violations:")
                    for violation in compliance_result['all_violations']:
                        print(f"     - {violation}")
                
                # Draw role compliance info
                annotated_frame = manager.draw_role_compliance_info(frame, compliance_result, person['bbox'])
                
                # Save result
                output_path = OUTPUT_DIR / "role_compliance.jpg"
                cv2.imwrite(str(output_path), annotated_frame)
                print(f"💾 Saved role compliance analysis to {output_path}")
                
                # Log results
                manager.log_role_compliance(compliance_result, str(test_image_path))
                print("📝 Logged role compliance to CSV")
            else:
                print("❌ No person detected in image")
        else:
            print("❌ Could not load test image")
    else:
        print("❌ Test image not found")

if __name__ == "__main__":
    test_role_manager()
