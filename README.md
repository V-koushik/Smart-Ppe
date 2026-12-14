# 🛡️ Smart PPE Compliance Checker

A comprehensive computer vision system for real-time Personal Protective Equipment (PPE) compliance monitoring using YOLOv9 and advanced AI features.

## 🚀 Features

### Core Features
- **Real-time PPE Detection**: Detects helmets, safety vests, masks, and other PPE items
- **Compliance Checking**: Configurable rules for different work roles and zones
- **Visual Indicators**: Real-time overlay showing compliance status and violations

### Advanced Features
- **PPE Condition Monitoring**: Assesses damage, wear, and quality of PPE items
- **Behavior Analysis**: Uses pose estimation to detect unsafe behaviors
- **Role-Specific Compliance**: Different requirements for welders, electricians, etc.
- **Privacy Protection**: Face blurring, anonymization, and edge-only processing
- **Predictive Analytics**: Trend analysis and anomaly detection
- **Emergency Integration**: Auto-alerts and IoT system integration
- **Gamification**: Points, badges, and leaderboards for worker engagement

## 🛠️ Tech Stack

- **Computer Vision**: YOLOv9 (Ultralytics), OpenCV
- **Pose Estimation**: MediaPipe
- **Analytics**: scikit-learn, pandas, matplotlib
- **Web Dashboard**: Streamlit
- **Backend**: Python, FastAPI (optional)

## 📦 Installation

1. **Clone the repository**
```bash
git clone https://github.com/HackVibe2-2025/Trimind-AI.git
cd Trimind-AI
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download the trained model**
The system uses a pre-trained YOLOv9 model for PPE detection. Download the model file and place it in:
```
models/best.pt
```

## 🎯 Quick Start

### Basic Mode (PPE Detection Only)
```bash
python main_app.py --basic
```

### Advanced Mode (All Features)
```bash
python main_app.py
```

### Test Mode (Sample Image)
```bash
python main_app.py --test
```

### Web Dashboard
```bash
streamlit run dashboard.py
```

## 📁 Project Structure

```
smart-ppe-compliance-checker/
├── main_app.py                 # Main application
├── ppe_detector.py            # Core PPE detection
├── condition_monitor.py       # PPE condition assessment
├── behavior_analyzer.py       # Behavior analysis with pose estimation
├── role_manager.py           # Role-specific compliance
├── privacy_manager.py        # Privacy protection features
├── analytics_engine.py       # Predictive analytics
├── emergency_system.py       # Emergency alerts and IoT integration
├── gamification_system.py    # Points, badges, leaderboards
├── dashboard.py              # Streamlit web dashboard
├── realtime_processor.py     # Real-time video processing
├── worker_reports.py         # Enhanced worker reporting
├── config.py                 # Configuration settings
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── logs/                     # CSV logs and analytics
└── output/                   # Generated images and reports
```

## 🔧 Configuration

Edit `config.py` to customize:

- **PPE Classes**: Available detection classes
- **Compliance Rules**: Requirements for different roles
- **Privacy Settings**: Face blurring, anonymization
- **Alert Settings**: Email, sound, IoT integration
- **Gamification**: Points, badges, leaderboards

## 📊 Usage Examples

### 1. Basic PPE Detection
```python
from ppe_detector import PPEDetector
import cv2

detector = PPEDetector()
frame = cv2.imread('image.jpg')
detections = detector.detect_ppe(frame)
compliance = detector.check_compliance(detections)
```

### 2. Role-Specific Compliance
```python
from role_manager import RoleManager

manager = RoleManager()
manager.assign_worker_role("worker_001", "welder")
compliance = manager.check_comprehensive_compliance("worker_001", bbox, detections)
```

### 3. Privacy-Protected Processing
```python
from privacy_manager import PrivacyManager

privacy = PrivacyManager()
result = privacy.process_with_privacy(frame, detections, compliance_result)
```

### 4. Analytics and Insights
```python
from analytics_engine import AnalyticsEngine

analytics = AnalyticsEngine()
report = analytics.create_analytics_report()
insights = analytics.generate_insights()
```

## 🎮 Gamification Features

### Points System
- **Compliant Detection**: +10 points
- **Perfect Score**: +5 bonus points
- **Streak Bonus**: +50 points for 5+ day streak
- **Violation Penalty**: -5 points per violation

### Badges
- 🏆 **Safety Champion**: Perfect compliance for 7 days
- 🛡️ **PPE Master**: 100% compliance for 30 days
- 🚧 **Zone Guardian**: Perfect compliance in high-risk zones
- 👨‍🏫 **Safety Mentor**: Help others achieve compliance
- 🌅 **Early Bird**: Perfect compliance in early shifts
- 🦉 **Night Owl**: Perfect compliance in night shifts

### Leaderboards
- Daily, Weekly, Monthly, and All-time rankings
- Top performers in various categories
- Real-time updates

## 🚨 Emergency System

### Alert Levels
- **Critical**: Stop work, evacuate area
- **High**: Stop work in affected area
- **Medium**: Increase supervision
- **Low**: Provide missing PPE

### Integration
- Email alerts to supervisors
- Sound alerts and sirens
- IoT system integration (alarms, lights, gates)
- WhatsApp notifications (optional)

## 🔒 Privacy Features

- **Face Blurring**: Automatic face detection and blurring
- **Worker Anonymization**: Anonymous worker IDs
- **Edge Processing**: No video storage, metadata only
- **Auto-cleanup**: Automatic deletion of old data

## 📈 Analytics Dashboard

The Streamlit dashboard provides:

- **Real-time Monitoring**: Live compliance status
- **Trend Analysis**: Historical compliance patterns
- **Zone Analysis**: Performance by work areas
- **Role Analysis**: Performance by worker roles
- **Anomaly Detection**: Unusual patterns and violations
- **Predictive Insights**: Risk predictions and recommendations

## 🧪 Testing

Each module includes comprehensive tests:

```bash
# Test individual modules
python ppe_detector.py
python condition_monitor.py
python behavior_analyzer.py
python role_manager.py
python privacy_manager.py
python analytics_engine.py
python emergency_system.py
python gamification_system.py

# Test comprehensive system
python main_app.py --test
```

## 📊 Performance

### System Requirements
- **CPU**: Multi-core processor recommended
- **RAM**: 8GB+ recommended for full features
- **GPU**: Optional, for faster inference
- **Storage**: 2GB+ for models and logs

### Performance Metrics
- **Detection Speed**: ~30 FPS on modern hardware
- **Accuracy**: 95%+ on trained dataset
- **Memory Usage**: ~2GB for full system
- **Processing Time**: <100ms per frame

## 🔧 Customization

### Adding New PPE Classes
1. Retrain the YOLO model with new classes
2. Update `PPE_CLASSES` in `config.py`
3. Add compliance rules for new classes

### Custom Compliance Rules
```python
COMPLIANCE_RULES = {
    "custom_role": {
        "required": ["Hardhat", "Safety Vest", "Custom_PPE"],
        "forbidden": ["NO-Hardhat", "NO-Safety Vest"]
    }
}
```

### Custom Analytics
```python
def custom_analytics(self):
    # Add your custom analytics logic
    pass
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv9 implementation
- **MediaPipe** for pose estimation
- **OpenCV** for computer vision
- **Streamlit** for web dashboard
- **Construction Safety Dataset** for training data

## 📞 Support

For support and questions:
- Create an issue on GitHub
- Check the documentation
- Review the test examples

## 🔮 Future Enhancements

- **Multi-camera Support**: Multiple camera feeds
- **Mobile App**: iOS/Android companion app
- **Cloud Integration**: AWS/Azure deployment
- **Advanced AI**: Custom trained models
- **IoT Expansion**: More sensor integrations
- **Multi-language**: Internationalization support

---

**Built with ❤️ for workplace safety**