"""
Configuration file for Smart PPE Compliance Checker
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
MODEL_PATH = PROJECT_ROOT / "archive (1)" / "runs" / "detect" / "yolov9e_ppe_css_50_epochs" / "weights" / "best.pt"
DATA_CONFIG = PROJECT_ROOT / "archive (1)" / "data.yaml"
LOGS_DIR = PROJECT_ROOT / "logs"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Create directories if they don't exist
LOGS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Model configuration
MODEL_CONFIDENCE = 0.5
MODEL_IOU_THRESHOLD = 0.45

# PPE Classes from the trained model
PPE_CLASSES = {
    0: "Hardhat",
    1: "Mask", 
    2: "NO-Hardhat",
    3: "NO-Mask",
    4: "NO-Safety Vest",
    5: "Person",
    6: "Safety Cone",
    7: "Safety Vest",
    8: "machinery",
    9: "vehicle"
}

# Compliance rules
COMPLIANCE_RULES = {
    "basic": {
        "required": ["Hardhat", "Safety Vest"],
        "forbidden": ["NO-Hardhat", "NO-Safety Vest", "NO-Mask"]
    },
    "welder": {
        "required": ["Hardhat", "Safety Vest", "Mask"],
        "forbidden": ["NO-Hardhat", "NO-Safety Vest", "NO-Mask"]
    },
    "electrician": {
        "required": ["Hardhat", "Safety Vest"],
        "forbidden": ["NO-Hardhat", "NO-Safety Vest"]
    },
    "general_worker": {
        "required": ["Hardhat", "Safety Vest"],
        "forbidden": ["NO-Hardhat", "NO-Safety Vest"]
    }
}

# Video settings
VIDEO_SETTINGS = {
    "width": 640,
    "height": 480,
    "fps": 30
}

# Logging settings
LOG_SETTINGS = {
    "csv_file": LOGS_DIR / "compliance_log.csv",
    "max_log_entries": 10000,
    "log_interval": 1  # seconds
}

# Alert settings
ALERT_SETTINGS = {
    "email_enabled": False,
    "whatsapp_enabled": False,
    "sound_alerts": True,
    "alert_cooldown": 30  # seconds
}

# Privacy settings
PRIVACY_SETTINGS = {
    "blur_faces": True,
    "anonymize_workers": True,
    "store_video": False,
    "edge_processing_only": True
}
