# 🦌 WildGuard AI — Installation Guide

**Deer Re-Identification & Neural Learning Suite | Gautam Lab**

This guide walks you through setting up the WildGuard AI system from scratch on a new machine.

---

## 📋 Table of Contents

1. [System Requirements](#1-system-requirements)
2. [Prerequisites](#2-prerequisites)
3. [Clone the Repository](#3-clone-the-repository)
4. [Python Environment Setup](#4-python-environment-setup)
5. [Install Dependencies](#5-install-dependencies)
6. [MySQL Database Setup](#6-mysql-database-setup)
7. [Model Weights Setup](#7-model-weights-setup)
8. [Run the Dashboard](#8-run-the-dashboard)
9. [Run the Pipeline (CLI)](#9-run-the-pipeline-cli)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| OS | Windows 10 / Ubuntu 20.04 | Windows 11 / Ubuntu 22.04 |
| Python | 3.9+ | 3.10 or 3.11 |
| RAM | 8 GB | 16 GB+ |
| GPU | NVIDIA (CUDA 11.8+) | RTX 3060 / RTX 4090 |
| Storage | 5 GB | 20 GB+ |
| MySQL | 8.0+ | 8.0+ |

> ✅ CPU-only mode works but is significantly slower for video processing.

---

## 2. Prerequisites

Before cloning, install the following tools:

### 2.1 Git
- Download from: https://git-scm.com/downloads
- Verify: `git --version`

### 2.2 Python 3.10 (Recommended)
- Download from: https://www.python.org/downloads/
- ✅ During install, check **"Add Python to PATH"**
- Verify: `python --version`

### 2.3 MySQL (via XAMPP — easiest on Windows)
- Download XAMPP from: https://www.apachefriends.org/
- Launch **XAMPP Control Panel** → Start **MySQL**
- Default credentials: `user=root`, `password=` *(empty)*

> Alternatively, install MySQL directly: https://dev.mysql.com/downloads/installer/

### 2.4 CUDA (Optional — for GPU acceleration)
- Download CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
- Required version: **CUDA 11.8 or 12.1**
- Verify: `nvcc --version`

---

## 3. Clone the Repository

```bash
git clone https://github.com/thapaprogress/deercode.git
cd deercode
```

---

## 4. Python Environment Setup

It is strongly recommended to use a **virtual environment** to avoid package conflicts.

### Windows (PowerShell / CMD)
```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS
```bash
python3 -m venv venv
source venv/bin/activate
```

> You should see `(venv)` at the start of your terminal prompt.

---

## 5. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### If you have a CUDA-capable GPU, install PyTorch with CUDA support:

```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

> Run this **before** `pip install -r requirements.txt` to get the correct torch version.

### Verify PyTorch + CUDA:
```python
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

---

## 6. MySQL Database Setup

### Step 1 — Start MySQL
- **XAMPP users**: Open XAMPP Control Panel → Click **Start** next to MySQL
- **Direct MySQL users**: Start the MySQL service from your OS

### Step 2 — Create the database and tables

```bash
python create_db.py
```

You should see:
```
✅ Database and tables created successfully.
```

### Step 3 — (Optional) Verify in browser
- Open: http://localhost/phpmyadmin
- Look for database: `deer_identification_db`
- Should contain tables: `individuals`, `images`, `videos`, `features`

### Changing database credentials
Edit `Main/db_config.py` if your MySQL has a different user/password:

```python
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',       # ← change if different
    'password': '',       # ← change if you set a password
    'database': 'deer_identification_db'
}
```

---

## 7. Model Weights Setup

> ⚠️ **Model weights (`.pt`, `.pth`) are NOT included in the repository** because `weights2.pt` is 109 MB (over GitHub's 100 MB limit).

You must download them from **Google Drive** and place them manually.

### 📥 Download from Google Drive

| File | Size | Google Drive Link |
|------|------|-------------------|
| `weights1.pt` | ~50 MB | [📥 Download](https://drive.google.com/drive/folders/16iFpGi2V0nzdxK2fRT62v9LFvliXkSVf?usp=sharing) |
| `weights2.pt` | ~109 MB | [📥 Download](https://drive.google.com/drive/folders/16iFpGi2V0nzdxK2fRT62v9LFvliXkSVf?usp=sharing) |
| `model_final.pth` | ~16 MB | [📥 Download](https://drive.google.com/drive/folders/16iFpGi2V0nzdxK2fRT62v9LFvliXkSVf?usp=sharing) |

> 💡 See the **README.md** on the GitHub repo page for updated download links.

### After downloading, place the files here:

```
deercode/
├── PartCropper/
│   ├── weights1.pt        ← place here
│   └── weights2.pt        ← place here
└── Main/
    └── ATN_model/
        └── model_final.pth  ← place here
```

### How to upload to Google Drive (for the repo owner)

1. Open **Google Drive**: https://drive.google.com
2. Create a folder called `WildGuard_AI_Weights`
3. Upload `weights1.pt`, `weights2.pt`, and `model_final.pth`
4. Right-click each file → **Share** → **Anyone with the link** → Copy link
5. Paste the links into the README.md table

---

## 8. Run the Dashboard

```bash
streamlit run streamlit_app.py
```

Then open your browser at: **http://localhost:8501**

The dashboard includes:
- 📊 **Dashboard** — System metrics overview
- 🎯 **Live Tracker + Re-ID** — Webcam / video file tracking
- ⚡ **5-Stage Pipeline** — Full processing pipeline
- 🧠 **Neural Learning** — Model retraining interface
- 📁 **Session Explorer** — Browse past results
- 🗄️ **Census Database** — View all known deer

---

## 9. Run the Pipeline (CLI)

To process a video file directly from the command line:

```bash
cd Main
python run_pipeline.py --video "path/to/your/video.mp4"
```

### Available options

| Argument | Default | Description |
|----------|---------|-------------|
| `--video` | *(required)* | Path to the input video file |
| `--load_version` | `None` | Load a specific model version (e.g. `7`) |
| `--dry_run` | `False` | Read-only mode (no DB writes) |
| `--interactive` | `True` | Interactive mode |
| `--conf_thresh` | `0.4` | Detection confidence threshold |
| `--iou_thresh` | `0.6` | NMS IoU threshold |
| `--track_buffer` | `300` | Tracker frame buffer |
| `--match_thresh` | `0.7` | Tracker matching threshold |

### Example with test video:
```bash
cd Main
python run_pipeline.py --video "../Test_Data/videos/test_videos/deer1_test1.mp4"
```

### Example with dry run (no database changes):
```bash
cd Main
python run_pipeline.py --video "../Test_Data/videos/test_videos/deer1_test1.mp4" --dry_run
```

---

## 10. Troubleshooting

### ❌ `ModuleNotFoundError: No module named 'torch'`
```bash
pip install torch torchvision
```

### ❌ `mysql.connector.errors.InterfaceError: ...`
- Make sure MySQL is running (XAMPP → Start MySQL)
- Verify your credentials in `Main/db_config.py`

### ❌ `FileNotFoundError: weights2.pt`
- Model weights are missing. Download and place them per [Section 7](#7-model-weights-setup)

### ❌ `lap` install fails on Windows
```bash
pip install lap --find-links https://github.com/rathaROG/lapx/releases
# or use lapx as a drop-in replacement:
pip install lapx
```

### ❌ `cython-bbox` install fails
```bash
pip install cython
pip install cython-bbox
```

### ❌ Streamlit shows blank page or import errors
```bash
# Make sure you're in the root project directory
cd deercode
streamlit run streamlit_app.py
```

### ❌ GPU not detected
```bash
python -c "import torch; print(torch.cuda.is_available())"
# If False, reinstall torch with the correct CUDA version (see Section 5)
```

---

## 📁 Project Structure

```
deercode/
├── Main/                      # Core processing scripts
│   ├── ATN_model/             # Re-ID model (SimpleCNN)
│   ├── TrackingSystem/        # YOLOX ByteTracker
│   ├── utils/                 # Part cropper, augmentation
│   ├── run_pipeline.py        # CLI pipeline entry point
│   ├── track_video_reid.py    # Stage 1: tracking
│   ├── main_processor.py      # Stage 2: identification
│   ├── Restudy_lib.py         # Core library
│   └── db_config.py           # Database config
├── retraining/                # Model retraining scripts
│   ├── retrain_main.py        # Standard retraining
│   ├── retrain_main_EWC.py    # EWC retraining
│   ├── config.py              # Training config
│   └── evaluator.py           # Model evaluation
├── PartCropper/               # YOLO detection weights (add manually)
├── Test_Data/                 # Test videos and images
├── streamlit_app.py           # Web dashboard
├── create_db.py               # Database initializer
├── requirements.txt           # Python dependencies
├── INSTALLATION.md            # This file
└── WORKFLOW_DOCUMENTATION.md  # Full system documentation
```

---

## 📬 Contact

For issues with model weights or the project setup, contact the **Gautam Lab** team.

- GitHub: https://github.com/thapaprogress/deercode
