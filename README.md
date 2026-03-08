# 🦌 WildGuard AI
### Autonomous Deer Re-Identification & Neural Learning Suite
**Gautam Lab** · PyTorch · YOLO · ByteTracker · MySQL · Streamlit

---

## ⚠️ Model Weights — Download Required

> The model weights are **not included** in this repository due to file size limits.  
> You **must download them manually** before running the system.

### 📥 Download Model Weights (Google Drive)

| File | Size | Destination | Download |
|------|------|-------------|----------|
| `weights1.pt` | ~50 MB | `PartCropper/weights1.pt` | [📥 Download from Google Drive](https://drive.google.com/drive/folders/16iFpGi2V0nzdxK2fRT62v9LFvliXkSVf?usp=sharing) |
| `weights2.pt` | ~109 MB | `PartCropper/weights2.pt` | [📥 Download from Google Drive](https://drive.google.com/drive/folders/16iFpGi2V0nzdxK2fRT62v9LFvliXkSVf?usp=sharing) |
| `model_final.pth` | ~16 MB | `Main/ATN_model/model_final.pth` | [📥 Download from Google Drive](https://drive.google.com/drive/folders/16iFpGi2V0nzdxK2fRT62v9LFvliXkSVf?usp=sharing) |

After downloading, place each file in the correct folder:
```
deercode/
├── PartCropper/
│   ├── weights1.pt        ← place here
│   └── weights2.pt        ← place here
└── Main/
    └── ATN_model/
        └── model_final.pth  ← place here
```

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/thapaprogress/deercode.git
cd deercode

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download model weights (see table above) and place in correct folders

# 5. Start MySQL and create database
python create_db.py

# 6. Launch dashboard
streamlit run streamlit_app.py
```

Then open: **http://localhost:8501**

---

## 📋 System Requirements

| Component | Requirement |
|-----------|-------------|
| Python | 3.9 – 3.11 |
| GPU | NVIDIA (CUDA 11.8+) recommended |
| RAM | 8 GB minimum |
| MySQL | 8.0+ |

---

## 📖 Documentation

- **Full Installation Guide** → [`INSTALLATION.md`](INSTALLATION.md)
- **System Architecture & Workflow** → [`WORKFLOW_DOCUMENTATION.md`](WORKFLOW_DOCUMENTATION.md)

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLO v8 |
| Tracking | YOLOX ByteTracker + Kalman Filter |
| Re-Identification | SimpleCNN (128-dim features) |
| Database | MySQL |
| Web Interface | Streamlit |
| Image Processing | OpenCV, PIL |

---

## 🗂️ Project Structure

```
deercode/
├── Main/                      # Core pipeline scripts
│   ├── ATN_model/             # Re-ID model (SimpleCNN)
│   ├── TrackingSystem/        # YOLOX ByteTracker
│   ├── utils/                 # Part cropper, augmentation
│   ├── run_pipeline.py        # CLI entry point
│   ├── track_video_reid.py    # Stage 1: Video tracking
│   ├── main_processor.py      # Stage 2: Identification + DB
│   ├── Restudy_lib.py         # Core identification library
│   └── db_config.py           # Database configuration
├── retraining/                # Incremental learning scripts
│   ├── retrain_main.py        # Standard retraining
│   ├── retrain_main_EWC.py    # Elastic Weight Consolidation
│   ├── retrain_main_Distillation.py  # Knowledge distillation
│   └── evaluator.py           # Model evaluation
├── PartCropper/               # ← Place weights1.pt & weights2.pt here
├── Test_Data/                 # Test videos (add your own)
├── streamlit_app.py           # Web dashboard
├── create_db.py               # Database initializer
├── requirements.txt           # Python dependencies
├── INSTALLATION.md            # Full setup guide
└── WORKFLOW_DOCUMENTATION.md  # Technical documentation
```

---

## 🧠 How It Works

```
Video Input
    │
    ▼
YOLO Detection (weights2.pt)
    │  Detects deer & body parts in each frame
    ▼
ByteTracker
    │  Assigns unique IDs, handles occlusion
    ▼
SimpleCNN Feature Extraction (model_final.pth)
    │  Extracts 128-dim feature vectors
    ▼
Statistical Matching (N-Sigma, Majority Vote)
    │  Identifies known vs unknown deer
    ▼
MySQL Database Storage
    │  Saves individuals, images, metadata
    ▼
Streamlit Dashboard
   Visualize results & trigger retraining
```

---

## 📬 Contact

**Gautam Lab** — Wildlife Re-Identification Research  
GitHub: https://github.com/thapaprogress/deercode
