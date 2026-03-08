# Deer Identification & Tracking System - Complete Workflow Documentation

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Models & Weights](#3-models--weights)
4. [Trained Weights Details](#4-trained-weights-details)
5. [Database Schema](#5-database-schema)
6. [Processing Pipeline](#6-processing-pipeline)
7. [Identification Algorithm](#7-identification-algorithm)
8. [Retraining System](#8-retraining-system)
9. [Configuration Parameters](#9-configuration-parameters)
10. [Output Files](#10-output-files)
11. [Web Interface](#11-web-interface)

---

## 1. Project Overview

### 1.1 Purpose
This is a comprehensive **Deer Re-Identification and Tracking System** designed for wildlife monitoring and individual animal identification. The system uses deep learning techniques to:

- Track multiple deer individuals in video footage
- Identify individual deer based on unique visual features
- Continuously improve identification accuracy through incremental learning
- Provide a user-friendly web interface for video processing

### 1.2 Core Capabilities
1. **Video Tracking**: Real-time deer detection and tracking using YOLOX ByteTracker
2. **Feature Extraction**: 128-dimensional feature vectors using custom SimpleCNN
3. **Individual Identification**: Statistical matching with mean + standard deviation approach
4. **Incremental Learning**: Retraining with EWC (Elastic Weight Consolidation) or Knowledge Distillation
5. **Database Management**: MySQL-based storage for individuals, images, and metadata

### 1.3 Technology Stack
| Component | Technology |
|-----------|------------|
| Deep Learning Framework | PyTorch |
| Object Detection | Ultralytics YOLO |
| Tracking | YOLOX ByteTracker |
| Database | MySQL |
| Web Interface | Streamlit |
| Image Processing | OpenCV, PIL |
| Data Augmentation | torchvision.transforms |

---

## 2. System Architecture

### 2.1 Main Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        MAIN PROCESSING PIPELINE                             │
└─────────────────────────────────────────────────────────────────────────────┘

    ┌──────────┐     ┌──────────────┐     ┌─────────────┐
    │  Video   │────▶│   Frame      │────▶│  YOLO       │
    │  Input   │     │  Extraction  │     │  Detection  │
    └──────────┘     └──────────────┘     └─────────────┘
                                                      │
                                                      ▼
                    ┌──────────────────────────────────────────────────┐
                    │           PART CROPPER (YOLO)                  │
                    │  - Deer body detection                         │
                    │  - Body parts: fullbody, face, body, ear, horn │
                    │  - Confidence threshold: 0.25                  │
                    └──────────────────────────────────────────────────┘
                                                      │
                                                      ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │                    BYTE TRACKER                                  │
    │  - Kalman Filter for motion prediction                          │
    │  - Unique ID assignment per deer                                │
    │  - Occlusion handling                                            │
    └──────────────────────────────────────────────────────────────────┘
                                                      │
                                                      ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │                  TRAJECTORY LINKING                               │
    │  - ID switch detection                                           │
    │  - Fragmented trajectory connection                              │
    │  - Time gap < 10 seconds                                         │
    │  - Distance threshold: frame_width × 0.8                        │
    └──────────────────────────────────────────────────────────────────┘
                                                      │
                    ┌───────────────────────────────┘
                    ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │              SIMPLECNN FEATURE EXTRACTION                        │
    │  - Input: 64×64 RGB image                                        │
    │  - Output: 128-dimensional feature vector                        │
    │  - L2 normalized                                                  │
    └──────────────────────────────────────────────────────────────────┘
                    │
                    ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │              IDENTIFICATION (Statistical Matching)                │
    │  - Gallery: mean + std of known individuals                      │
    │  - Euclidean distance calculation                               │
    │  - N-Sigma threshold: 3.0σ                                      │
    │  - Outlier ratio: 20%                                            │
    │  - Majority voting: 70% threshold                               │
    └──────────────────────────────────────────────────────────────────┘
                    │
                    ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │                    DATABASE STORAGE                              │
    │  - individuals table                                             │
    │  - images table                                                  │
    │  - videos table                                                  │
    └──────────────────────────────────────────────────────────────────┘
```

### 2.2 Retraining Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RETRAINING PIPELINE                                  │
└─────────────────────────────────────────────────────────────────────────────┘

    ┌──────────────┐     ┌────────────────┐     ┌─────────────────┐
    │  Database    │────▶│  Data Loader   │────▶│  Triplet Loss   │
    │  (New + Old) │     │  (Hard Mining) │     │  Training       │
    └──────────────┘     └────────────────┘     └─────────────────┘
                                                            │
                                                            ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │                      MODEL UPDATE                                │
    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐│
    │  │  Standard   │  │    EWC      │  │   Knowledge            ││
    │  │  Retraining │  │  (Elastic   │  │   Distillation         ││
    │  │             │  │  Weight     │  │                        ││
    │  │             │  │  Consolidation) │                       ││
    │  └─────────────┘  └─────────────┘  └─────────────────────────┘│
    └──────────────────────────────────────────────────────────────────┘
                                                            │
                                                            ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │                      MODEL STORAGE                               │
    │  - model_final.pth (latest)                                     │
    │  - model_vX.pth (archive)                                       │
    └──────────────────────────────────────────────────────────────────┘
```

### 2.3 Directory Structure

```
gautam_lab/
├── Main/                           # Main processing scripts
│   ├── ATN_model/                  # Re-identification model
│   │   ├── model.py               # SimpleCNN architecture
│   │   ├── model_final.pth        # Latest trained weights
│   │   ├── model_v4.pth           # Archived version 4
│   │   └── model_v7.pth           # Archived version 7
│   ├── TrackingSystem/            # YOLOX tracking
│   │   └── yolox/
│   │       ├── tracker/           # ByteTracker implementation
│   │       │   ├── byte_tracker.py
│   │       │   ├── kalman_filter.py
│   │       │   ├── matching.py
│   │       │   └── basetrack.py
│   │       └── utils/
│   ├── utils/                      # Utility functions
│   │   ├── part_cropper.py        # YOLO-based part detection
│   │   └── image_augment.py       # Data augmentation
│   ├── main_processor.py           # Main identification processor
│   ├── track_video_reid.py        # Video tracking processor
│   ├── Restudy_lib.py             # Core identification library
│   ├── db_config.py               # Database configuration
│   └── streamlit_app.py            # Web interface
├── retraining/                     # Retraining scripts
│   ├── model.py                   # Model loading/saving
│   ├── config.py                  # Training configuration
│   ├── dataset.py                 # Dataset class
│   ├── trainer.py                 # Standard training
│   ├── trainer_EWC.py            # EWC training
│   ├── trainer_Distillation.py    # Distillation training
│   ├── retrain_main.py            # Main retraining script
│   ├── retrain_main_EWC.py        # EWC retraining
│   ├── retrain_main_Distillation.py # Distillation retraining
│   ├── evaluator.py              # Model evaluation
│   ├── database.py               # Database operations
│   └── model_archive/            # Archived model versions
├── PartCropper/                   # Detection models
│   ├── weights1.pt               # Detection weights v1
│   └── weights2.pt               # Detection weights v2
├── Test_Data/                     # Test data directory
├── streamlit_app.py               # Web interface entry
├── WORKFLOW_DOCUMENTATION.md     # This file
└── README.md                     # Project readme
```

---

## 3. Models & Weights

### 3.1 Detection Model (PartCropper/YOLO)

**Purpose**: Detect deer and their body parts in video frames

**Location**: `PartCropper/weights1.pt`, `PartCropper/weights2.pt`

**Architecture**: Ultralytics YOLO (YOLOv8-based)

**Detectable Parts**:
| Part Name | Description |
|-----------|-------------|
| deer | Full deer body |
| body | Deer body (torso) |
| face | Deer face |
| ear | Deer ear |
| horn | Deer antlers/horn |

**Configuration**:
- Detection confidence threshold: 0.25 (for tracking)
- Part detection confidence threshold: 0.5 (for cropping)
- NMS IoU threshold: 0.6

**Model Loading Code**:
```python
from ultralytics import YOLO
model = YOLO('PartCropper/weights2.pt')
results = model(image_pil, verbose=False, conf=0.25)
```

### 3.2 Re-Identification Model (SimpleCNN)

**Purpose**: Extract 128-dimensional feature vectors for deer identification

**Location**: `Main/ATN_model/`

**Architecture Details**:

```python
class SimpleCNN(nn.Module):
    def __init__(self, feature_dim=128):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)    # 3 → 32 channels
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)   # 32 → 64 channels
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)                # 2×2 max pool
        
        # Fully connected layers
        self.fc1_input_dim = 64 * 16 * 16             # After two pools: 64→32→16
        self.fc1 = nn.Linear(self.fc1_input_dim, 256)
        self.fc2 = nn.Linear(256, self.feature_dim)   # Output: 128-dim
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))          # Conv1 → ReLU → Pool
        x = self.pool(F.relu(self.conv2(x)))          # Conv2 → ReLU → Pool
        x = x.view(x.size(0), -1)                   # Flatten
        x = F.relu(self.fc1(x))                      # FC1 → ReLU
        x = self.fc2(x)                               # FC2 (no activation)
        x = F.normalize(x, p=2, dim=1)               # L2 Normalization
        return x
```

**Network Architecture Diagram**:

```
Input Image (64×64×3)
         │
         ▼
    ┌─────────┐
    │ Conv2d  │ 3→32, kernel=3, padding=1
    │ ReLU    │
    └─────────┘
         │
         ▼
    ┌─────────┐
    │MaxPool2d│ 2×2, stride=2
    └─────────┘
         │
         ▼
    ┌─────────┐
    │ Conv2d  │ 32→64, kernel=3, padding=1
    │ ReLU    │
    └─────────┘
         │
         ▼
    ┌─────────┐
    │MaxPool2d│ 2×2, stride=2
    └─────────┘
         │
         ▼
   Flatten (64×16×16 = 16384)
         │
         ▼
    ┌─────────┐
    │ Linear  │ 16384 → 256
    │ ReLU    │
    └─────────┘
         │
         ▼
    ┌─────────┐
    │ Linear  │ 256 → 128
    └─────────┘
         │
         ▼
    ┌─────────────┐
    │L2Normalize  │ p=2, dim=1
    └─────────────┘
         │
         ▼
  Feature Vector (128)
```

**Input Specifications**:
| Property | Value |
|----------|-------|
| Image Size | 64 × 64 pixels |
| Color Mode | RGB (3 channels) |
| Tensor Shape | (batch_size, 3, 64, 64) |
| Value Range | [0, 1] (normalized) |

**Output Specifications**:
| Property | Value |
|----------|-------|
| Feature Dimension | 128 |
| Normalization | L2 normalized |
| Tensor Shape | (batch_size, 128) |

### 3.3 Tracking Model (YOLOX ByteTracker)

**Purpose**: Track deer across video frames and maintain unique identities

**Location**: `Main/TrackingSystem/yolox/tracker/byte_tracker.py`

**Algorithm**: BYTETrack (ByteTracker) with Kalman Filter

**Key Components**:

1. **Kalman Filter** (`kalman_filter.py`)
   - 7-dimensional state: [x, y, a, h, vx, vy, va]
   - Position (x, y), aspect ratio (a), height (h), velocities
   - Constant velocity motion model

2. **STrack Class** (`basetrack.py`)
   - Single target tracklet
   - States: Tracked, Lost, Removed
   - Track ID management

3. **BYTETracker** (`byte_tracker.py`)
   - Two-stage association: high confidence → low confidence
   - Track buffer: 300 frames
   - Match threshold: 0.7

**Tracking Parameters**:
| Parameter | Value | Description |
|-----------|-------|-------------|
| track_thresh | 0.4 | Detection confidence threshold |
| track_buffer | 300 | Frames to keep lost tracks |
| match_thresh | 0.7 | IoU matching threshold |
| mot20 | False | MOT20 evaluation mode |

---

## 4. Trained Weights Details

### 4.1 Complete Weights Table

| File Name | Purpose | Location | Version | Description |
|-----------|---------|----------|---------|-------------|
| weights1.pt | Part Detection v1 | PartCropper/ | - | YOLO model for deer part detection |
| weights2.pt | Part Detection v2 | PartCropper/ | - | Updated YOLO model for deer part detection |
| model_final.pth | Re-ID (Latest) | Main/ATN_model/ | Latest | Current production SimpleCNN model |
| model_v4.pth | Re-ID Archive | Main/ATN_model/ | v4 | Archived version 4 |
| model_v7.pth | Re-ID Archive | Main/ATN_model/ | v7 | Archived version 7 |

### 4.2 Weight File Details

**PartCropper/weights1.pt**
- Purpose: Detect deer body parts in images
- Model: YOLOv8-based custom training
- Input: Full frame images
- Output: Bounding boxes with class labels (deer, body, face, ear, horn)
- Confidence threshold: 0.25 (detection), 0.5 (parts)

**PartCropper/weights2.pt**
- Purpose: Enhanced deer part detection
- Model: YOLOv8-based (updated version)
- Improvements over weights1.pt: Better accuracy on occluded parts
- Used by: PartCropper class in `Main/utils/part_cropper.py`

**Main/ATN_model/model_final.pth**
- Purpose: Deer re-identification
- Model: SimpleCNN (128-dim output)
- Training: Hard Negative Mining Triplet Loss
- Data: Representative images from database
- Loaded by: `Restudy_lib.initialize_models()`

**Main/ATN_model/model_v4.pth, model_v7.pth**
- Purpose: Model versioning and rollback
- Format: PyTorch state_dict
- Loading: Via --load_version argument in retraining scripts
- Archive location: `retraining/model_archive/`

### 4.3 Model Versioning System

The system maintains model versions in two locations:

1. **Active Model**: `Main/ATN_model/model_final.pth`
   - Always points to the latest production model
   - Used by default in main processing

2. **Archived Versions**: `retraining/model_archive/model_vX.pth`
   - Named: `model_v1.pth`, `model_v2.pth`, ..., `model_v7.pth`
   - Preserved for rollback and comparison
   - Can be loaded using `--load_version` argument

**Loading Specific Versions**:
```bash
# Load version 4 for processing
python retrain_main.py --load_version 4

# Load version 7 for processing
python retrain_main.py --load_version 7
```

---

## 5. Database Schema

### 5.1 Database Configuration

**Connection Settings** (from `Main/db_config.py`):
```python
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'deer_identification_db',
    'port': 3306
}
```

### 5.2 Database Diagrams

```
┌─────────────────────┐       ┌─────────────────────┐
│    individuals      │       │       videos        │
├─────────────────────┤       ├─────────────────────┤
│ id (PK)             │       │ id (PK)             │
│ name                │       │ video_name          │
│ is_trained          │       │ created_at          │
│ created_at          │       │ location (optional) │
└─────────┬───────────┘       │ timestamp(optional) │
          │                   └─────────────────────┘
          │ 1:N
          ▼
┌─────────────────────────────────────────────────────┐
│                      images                          │
├─────────────────────────────────────────────────────┤
│ id (PK)                                             │
│ individual_id (FK → individuals.id)                 │
│ file_path                                           │
│ part_type (ENUM: 'fullbody', 'face', 'body')       │
│ source_video                                        │
│ frame_number                                        │
│ is_augmented (BOOLEAN)                             │
│ is_representative (BOOLEAN)                        │
└─────────────────────────────────────────────────────┘
```

### 5.3 Table Definitions

#### 5.3.1 individuals Table

**Purpose**: Store deer individual records

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | INT | PRIMARY KEY, AUTO_INCREMENT | Unique identifier |
| name | VARCHAR(255) | NOT NULL, UNIQUE | Deer name (e.g., "deer1", "deer2") |
| is_trained | BOOLEAN | DEFAULT FALSE | Whether model has been trained on this individual |
| created_at | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP | Record creation time |

**Example Records**:
| id | name | is_trained | created_at |
|----|------|------------|------------|
| 1 | deer1 | TRUE | 2024-01-15 10:30:00 |
| 2 | deer2 | TRUE | 2024-01-15 10:35:00 |
| 3 | deer3 | FALSE | 2024-01-16 14:20:00 |

**SQL Definition**:
```sql
CREATE TABLE individuals (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(255) NOT NULL UNIQUE,
    is_trained BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### 5.3.2 images Table

**Purpose**: Store image metadata and file paths

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | INT | PRIMARY KEY, AUTO_INCREMENT | Unique identifier |
| individual_id | INT | FK → individuals.id | Reference to deer |
| file_path | VARCHAR(512) | NOT NULL | Full path to image file |
| part_type | ENUM | 'fullbody', 'face', 'body' | Type of deer part |
| source_video | VARCHAR(255) | NULL | Source video name |
| frame_number | INT | NULL | Frame number in video |
| is_augmented | BOOLEAN | DEFAULT FALSE | Whether image is augmented |
| is_representative | BOOLEAN | DEFAULT FALSE | Whether used as gallery representative |

**SQL Definition**:
```sql
CREATE TABLE images (
    id INT PRIMARY KEY AUTO_INCREMENT,
    individual_id INT,
    file_path VARCHAR(512) NOT NULL,
    part_type ENUM('fullbody', 'face', 'body') NOT NULL,
    source_video VARCHAR(255),
    frame_number INT,
    is_augmented BOOLEAN DEFAULT FALSE,
    is_representative BOOLEAN DEFAULT FALSE,
    FOREIGN KEY (individual_id) REFERENCES individuals(id)
);
```

#### 5.3.3 videos Table

**Purpose**: Track processed videos

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | INT | PRIMARY KEY, AUTO_INCREMENT | Unique identifier |
| video_name | VARCHAR(255) | NOT NULL, UNIQUE | Video file name |
| created_at | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP | Processing time |

**SQL Definition**:
```sql
CREATE TABLE videos (
    id INT PRIMARY KEY AUTO_INCREMENT,
    video_name VARCHAR(255) NOT NULL UNIQUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 5.4 Database Operations

**Key Functions** (from `retraining/database.py` and `Main/Restudy_lib.py`):

| Function | Purpose |
|----------|---------|
| `get_db_connection()` | Establish MySQL connection |
| `ensure_video_exists_db()` | Register new video or verify existing |
| `create_new_deer_entry_db()` | Create new deer record (auto-increment name) |
| `add_image_record_db()` | Insert image metadata |
| `get_representative_features()` | Retrieve representative images for gallery |
| `load_all_known_features_gallery()` | Build identification gallery |
| `get_untrained_individuals()` | Get individuals needing training |
| `get_image_paths_for_training()` | Retrieve training image paths |
| `mark_individuals_as_trained()` | Update training status |

---

## 6. Processing Pipeline

### 6.1 Pipeline Overview

The complete processing pipeline consists of 8 main steps:

```
Step 1: Video Input → Step 2: Detection → Step 3: Tracking
    ↓                      ↓                    ↓
Frame Extraction     YOLO Inference      ByteTracker
    ↓                      ↓                    ↓
Step 8: Storage ← Step 7: Identification ← Step 6: Feature Extraction
    ↓                      ↓                    ↓
Database Update      Gallery Matching     SimpleCNN
```

### 6.2 Step-by-Step Details

#### Step 1: Video Input & Frame Extraction

**File**: `Main/track_video_reid.py`

**Process**:
1. Load video using OpenCV
2. Extract frames at specified intervals
3. Convert BGR (OpenCV) to RGB (PIL) format

**Code Snippet**:
```python
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Process every 0.5 seconds
PROCESS_INTERVAL_SECONDS = 0.5
current_time_sec = frame_id / fps

if (current_time_sec - last_processed_time) < PROCESS_INTERVAL_SECONDS:
    continue  # Skip this frame
```

**Output**: RGB images ready for detection

#### Step 2: Object Detection (YOLO)

**File**: `Main/utils/part_cropper.py`

**Process**:
1. Run YOLO inference on each frame
2. Filter deer detections (confidence > 0.1)
3. Apply Non-Maximum Suppression (NMS)

**Code Snippet**:
```python
from torchvision.ops import nms as apply_nms

# Run detection
all_parts = part_cropper.detect_parts(frame_pil)
deer_detections = [p for p in all_parts if p['name'] == 'deer' and p['conf'] > 0.1]

# Apply NMS
boxes = torch.tensor([p['box'] for p in deer_detections], dtype=torch.float32)
scores = torch.tensor([p['conf'] for p in deer_detections], dtype=torch.float32)
indices = apply_nms(boxes, scores, iou_threshold=0.6)
filtered_deer_detections = [deer_detections[i] for i in indices]
```

**Parameters**:
- Detection threshold: 0.1 (for tracking)
- NMS IoU threshold: 0.6
- Part detection threshold: 0.5

#### Step 3: Tracking (ByteTracker)

**File**: `Main/TrackingSystem/yolox/tracker/byte_tracker.py`

**Process**:
1. Initialize BYTETracker with configuration
2. Update tracks with new detections
3. Assign and manage unique IDs

**Code Snippet**:
```python
class Args:
    track_thresh = 0.4
    track_buffer = 300
    match_thresh = 0.7
    mot20 = False

tracker = BYTETracker(Args())
online_targets = tracker.update(detections, frame_pil.size[::-1], frame_pil.size[::-1])
```

**Tracking Flow**:
```
New Detections
      │
      ▼
┌─────────────────┐
│ High Confidence │──→ First association
│   Detections    │
└─────────────────┘
      │
      ▼
┌─────────────────┐
│ Low Confidence  │──→ Second association
│   Detections    │
└─────────────────┘
      │
      ▼
   Track Update
```

#### Step 4: Occlusion Filtering

**File**: `Main/track_video_reid.py`

**Process**:
1. Calculate overlap area between bounding boxes
2. Determine if deer is occluded by another deer

**Code Snippet**:
```python
def calculate_overlap_area(box1, box2):
    x1_inter, y1_inter = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2_inter, y2_inter = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
    return inter_area

# Check occlusion
OCCLUSION_THRESHOLD = 0.1  # 10%
overlap_ratio = overlap_area / area_a
if overlap_ratio > OCCLUSION_THRESHOLD:
    is_occluded = True
```

**Filtered Images**: Only non-occluded images are saved for identification

#### Step 5: Trajectory Linking

**File**: `Main/track_video_reid.py`

**Process**:
1. Detect ID switches (abnormal movement)
2. Link fragmented trajectories
3. Handle ID reassignment

**ID Switch Detection**:
```python
# Threshold for abnormal movement
x_move_thresh, y_move_thresh = 260, 230

for i in range(1, len(positions)):
    dx, dy = abs(p1[0] - p2[0]), abs(p1[1] - p2[1])
    if dx > x_move_thresh or dy > y_move_thresh:
        outlier_ids.add(uid)  # Mark as outlier
```

**Trajectory Linking Criteria**:
- Time gap: < 10 seconds (fps × 10 frames)
- Distance threshold: < frame_width × 0.8
- Scoring: `score = distance × 4 + time_diff`

#### Step 6: Feature Extraction (SimpleCNN)

**File**: `Main/Restudy_lib.py`

**Process**:
1. Resize cropped image to 64×64
2. Convert to tensor
3. Forward pass through SimpleCNN
4. Extract 128-dimensional feature vector

**Code Snippet**:
```python
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

def get_feature_vector(image_pil):
    img_tensor = transform(image_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feature = ATN_MODEL(img_tensor)
    return feature.cpu().numpy().flatten()  # Shape: (128,)
```

**Output**: 128-dimensional L2-normalized feature vector

#### Step 7: Identification (Statistical Matching)

**File**: `Main/Restudy_lib.py`

**Process**:
1. Load gallery (mean + std of known individuals)
2. Calculate distance to each gallery entry
3. Apply N-Sigma threshold
4. Apply outlier ratio check
5. Majority voting for final decision

**Detailed Algorithm** (See Section 7)

#### Step 8: Database Storage

**Files**: `Main/main_processor.py`, `Main/Restudy_lib.py`

**Process**:
1. Register new individuals if unknown
2. Save representative images
3. Store metadata in MySQL

**Representative Image Selection**:
- Maximum: 50 images per individual
- Diversity threshold: 0.7 (distance between representatives)
- First 10 images are automatically selected
- After 10, diversity check is applied

---

## 7. Identification Algorithm

### 7.1 Algorithm Overview

The identification system uses a **statistical matching approach** with mean and standard deviation:

```
Query │
     ▼
┌──────────── Image
    ─┐
│  Feature    │  SimpleCNN → 128-dim vector
│  Extraction │
└─────────────┘
     │
     ▼
┌──────────────────────────────────────────────────────────────┐
│                    GALLERY MATCHING                           │
│  1. Calculate distance to each individual's mean            │
│  2. Find minimum distance                                    │
│  3. Check if distance < threshold                           │
│  4. Apply N-Sigma outlier detection                         │
│  5. Apply outlier ratio check                                │
└──────────────────────────────────────────────────────────────┘
     │
     ▼
┌──────────────────────────────────────────────────────────────┐
│                    MAJORITY VOTING                            │
│  - Collect votes from all images in group                   │
│  - Apply 70% threshold for final decision                   │
└──────────────────────────────────────────────────────────────┘
     │
     ▼
   Result: {known_id} or {unknown}
```

### 7.2 Gallery Construction

**From Database**:
```python
def load_all_known_features_gallery():
    # Get all trained individuals
    cursor.execute("SELECT id, name FROM individuals WHERE is_trained = TRUE")
    
    for each individual:
        # Get representative images
        cursor.execute("""
            SELECT file_path FROM images 
            WHERE individual_id = %s AND is_representative = TRUE 
            AND part_type = 'fullbody'
        """, (ind_id,))
        
        # Extract features
        features = [get_feature_vector(img) for img in representative_images]
        
        # Calculate statistics
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0) if len(features) > 1 else zeros
```

**Gallery Structure**:
```
Gallery = {
    'means': np.array of shape (N_individuals, 128),
    'stds': np.array of shape (N_individuals, 128),
    'labels': ['deer1', 'deer2', ...]
}
```

### 7.3 Distance Calculation

**Euclidean Distance**:
```python
def identify_individual(query_feature, gallery_means_np, gallery_labels, gallery_stds_np, threshold):
    # Step 1: Calculate distance to each gallery mean
    distances = np.linalg.norm(gallery_means_np - query_feature, axis=1)
    
    # Step 2: Find minimum distance
    min_dist_index = np.argmin(distances)
    min_distance = distances[min_dist_index]
    predicted_label = gallery_labels[min_dist_index]
```

**Mathematical Form**:
```
d(i, q) = ||μ_i - q||_2

where:
    μ_i = mean feature vector of individual i (128-dim)
    q = query feature vector (128-dim)
    ||·||_2 = Euclidean norm
```

### 7.4 N-Sigma Outlier Detection

**Purpose**: Detect if query is an outlier even if distance is small

**Method**:
```python
# Get statistics of closest individual
closest_mean = gallery_means_np[min_dist_index]
closest_std = gallery_stds_np[min_dist_index]

# Calculate difference per dimension
diff = np.abs(query_feature - closest_mean)

# Calculate tolerance per dimension
N_SIGMA_THRESHOLD = 3.0
tolerance = N_SIGMA_THRESHOLD * closest_std

# Minimum tolerance to avoid zero division
tolerance_min = 0.05
tolerance = np.maximum(tolerance, tolerance_min)

# Count outlier dimensions
outlier_dimensions = np.sum(diff > tolerance)
outlier_ratio = outlier_dimensions / 128
```

**Mathematical Form**:
```
outlier_dimensions = Σ_i (|q_i - μ_i| > max(3.0 × σ_i, 0.05))

if outlier_dimensions / 128 > 0.20:
    → REJECT (unknown)
else:
    → ACCEPT (known)
```

### 7.5 Threshold Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| REID_DISTANCE_THRESHOLD | 0.6 | Maximum distance to consider "known" |
| N_SIGMA_THRESHOLD | 3.0 | Standard deviations for tolerance |
| OUTLIER_RATIO_THRESHOLD | 0.20 | Maximum outlier dimension ratio (20%) |
| IDENTIFICATION_THRESHOLD | 0.7 | Voting threshold (70%) |

### 7.6 Majority Voting

**Process**:
```python
# After processing all images in a group
known_labels = [r['result_label'] for r in results if r['result_label'] != "unknown"]

if known_labels:
    most_common_label, count = Counter(known_labels).most_common(1)[0]
    
    # Check if threshold is met
    if count / len(identification_results) >= 0.7:
        final_label = most_common_label
    else:
        final_label = "unknown"
else:
    final_label = "unknown"
```

---

## 8. Retraining System

### 8.1 Retraining Overview

The retraining system allows the model to learn new deer individuals without forgetting previously learned ones. Three approaches are available:

```
┌─────────────────────────────────────────────────────────────────┐
│                    RETRAINING APPROACHES                        │
├───────────────────┬───────────────────┬─────────────────────────┤
│   Standard        │      EWC          │    Distillation         │
│   Retraining      │  (Elastic Weight  │  (Knowledge            │
│                   │  Consolidation)   │    Distillation)       │
├───────────────────┼───────────────────┼─────────────────────────┤
│ Uses all data    │ Preserves old     │ Uses old model as       │
│ (old + new)      │ knowledge via     │ teacher for new         │
│                   │ Fisher Matrix     │ model training          │
├───────────────────┼───────────────────┼─────────────────────────┤
│ Fastest          │ Moderate          │ Moderate                │
│                   │                   │                         │
├───────────────────┼───────────────────┼─────────────────────────┤
│ Catastrophic     │ Reduces           │ Best knowledge          │
│ forgetting       │ forgetting        │ preservation            │
│ risk             │                   │                         │
└───────────────────┴───────────────────┴─────────────────────────┘
```

### 8.2 Standard Retraining

**File**: `retraining/retrain_main.py`

**Process**:
1. Load latest model
2. Get new + old individual data from database
3. Train with Hard Negative Mining Triplet Loss
4. Save updated model

**Training Data**:
- New individuals: All representative images (max 50)
- Old individuals: 30 part samples each (face/body)

**Training Configuration**:
```python
# From retraining/config.py
LEARNING_RATE = 0.0001
BATCH_SIZE = 8
NUM_EPOCHS = 500
TRIPLET_MARGIN = 0.5
MAX_REPRESENTATIVE_IMAGES = 50
OLD_PART_SAMPLE_COUNT = 30
```

### 8.3 Hard Negative Mining Triplet Loss

**File**: `retraining/trainer.py`

**Purpose**: Improve feature discrimination by focusing on hard examples

**Algorithm**:
```python
def get_hard_triplets(embeddings, labels, margin):
    distances = torch.cdist(embeddings, embeddings, p=2) ** 2
    
    for anchor_idx in range(batch_size):
        anchor_label = labels[anchor_idx]
        
        # Hardest Positive (furthest positive)
        positive_indices = (labels == anchor_label)
        d_aps = distances[anchor_idx, positive_indices]
        d_ap_hard = torch.max(d_aps)
        
        # Hardest Negative (closest negative)
        negative_indices = (labels != anchor_label)
        d_ans = distances[anchor_idx, negative_indices]
        d_an_hard = torch.min(d_ans)
        
        # Triplet condition
        if d_ap_hard - d_an_hard + margin > 0:
            hard_triplets.append((d_ap_hard, d_an_hard))
```

**Loss Calculation**:
```python
def triplet_loss_hard_mining(hard_ap_distances, hard_an_distances, margin):
    loss = F.relu(hard_ap_distances - hard_an_distances + margin)
    non_zero_loss = loss[loss > 0]
    return non_zero_loss.mean()
```

### 8.4 EWC (Elastic Weight Consolidation)

**File**: `retraining/trainer_EWC.py`

**Purpose**: Prevent catastrophic forgetting by penalizing changes to important weights

**Fisher Information Matrix**:
```python
def compute_fisher_matrix(model, dataloader, device):
    fisher_diag = {}
    for name, param in model.named_parameters():
        fisher_diag[name] = torch.zeros_like(param.data)
    
    model.eval()
    for images, labels in dataloader:
        embeddings = model(images)
        loss = ...  # Calculate task loss
        
        # Compute gradient
        model.zero_grad()
        loss.backward()
        
        # Accumulate Fisher information
        for name, param in model.named_parameters():
            if param.grad is not None:
                fisher_diag[name] += param.grad.data ** 2
    
    # Average Fisher
    for name in fisher_diag:
        fisher_diag[name] /= total_samples
    
    return fisher_diag
```

**EWC Loss**:
```python
def ewc_loss(model, fisher_dict, optimal_params, lambda_ewc):
    loss = standard_loss  # Task loss
    
    # EWC penalty
    for name, param in model.named_parameters():
        loss += lambda_ewc * fisher_dict[name] * (param - optimal_params[name]) ** 2
    
    return loss
```

### 8.5 Knowledge Distillation

**File**: `retraining/trainer_Distillation.py`

**Purpose**: Transfer knowledge from old model to new model

**Process**:
1. Load old model (teacher)
2. Train new model (student)
3. Use both hard labels and soft labels from teacher

**Distillation Loss**:
```python
def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.5):
    # Soft target loss (KL divergence)
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / temperature),
        F.softmax(teacher_logits / temperature)
    ) * (temperature ** 2)
    
    # Hard target loss (cross entropy)
    hard_loss = F.cross_entropy(student_logits, labels)
    
    # Combined loss
    return alpha * soft_loss + (1 - alpha) * hard_loss
```

### 8.6 Training Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                     TRAINING PIPELINE                           │
└─────────────────────────────────────────────────────────────────┘

START
  │
  ▼
┌───────────────────┐
│ Check for new     │
│ individuals       │
└───────────────────┘
  │
  ├── No new individuals → END
  │
  ▼
┌───────────────────┐
│ Load model        │◄── Optional: --load_version X
│ (latest or vX)    │
└───────────────────┘
  │
  ▼
┌───────────────────┐
│ Prepare dataset   │
│ - New: all reps   │
│ - Old: 30 parts   │
└───────────────────┘
  │
  ▼
┌───────────────────┐
│ Training loop     │◄── 500 epochs (default)
│ - Hard mining    │
│ - Backprop       │
│ - Optimize       │
└───────────────────┘
  │
  ▼
┌───────────────────┐
│ Save model        │
│ - model_final.pth│
│ - model_vX.pth   │
└───────────────────┘
  │
  ▼
┌───────────────────┐
│ Evaluate model    │
│ - Build gallery   │
│ - Test accuracy   │
│ - t-SNE plot      │
└───────────────────┘
  │
  ▼
┌───────────────────┐
│ Update database   │
│ - Mark trained    │
│ - Log results    │
└───────────────────┘
  │
  ▼
     END
```

---

## 9. Configuration Parameters

### 9.1 Main Processing Parameters

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| ATN_MODEL_PATH | main_processor.py | ATN_model/model_final.pth | Path to Re-ID model |
| PART_CROPPER_MODEL_PATH | main_processor.py | ../PartCropper/weights1.pt | Path to detection model |
| REID_DISTANCE_THRESHOLD | main_processor.py | 0.6 | Max distance for "known" identification |
| IDENTIFICATION_THRESHOLD | main_processor.py | 0.7 | Voting threshold (70%) |
| MAX_REPRESENTATIVE_IMAGES | main_processor.py | 50 | Max representative images per individual |
| DIVERSITY_THRESHOLD | main_processor.py | 0.7 | Min distance between representatives |
| UNREGISTERED_SAVE_DIR | main_processor.py | ../Test_Data/unknown_deer | Path for unknown deer images |

### 9.2 Tracking Parameters

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| PROCESS_INTERVAL_SECONDS | track_video_reid.py | 0.5 | Frame processing interval |
| OCCLUSION_THRESHOLD | track_video_reid.py | 0.1 | Occlusion detection (10%) |
| MIN_ANCHOR_DISTANCE_PIXELS | track_video_reid.py | 150 | Minimum anchor distance |
| track_thresh | byte_tracker.py | 0.4 | Detection confidence threshold |
| track_buffer | byte_tracker.py | 300 | Frames to keep lost tracks |
| match_thresh | byte_tracker.py | 0.7 | IoU matching threshold |

### 9.3 Identification Parameters

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| N_SIGMA_THRESHOLD | Restudy_lib.py | 3.0 | Standard deviations for outlier |
| OUTLIER_RATIO_THRESHOLD | Restudy_lib.py | 0.20 | Max outlier ratio (20%) |
| N_SIGMA_THRESHOLD | Restudy_lib.py | 3.0 | Tolerance multiplier |

### 9.4 Retraining Parameters

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| LEARNING_RATE | config.py | 0.0001 | Optimizer learning rate |
| BATCH_SIZE | config.py | 8 | Training batch size |
| NUM_EPOCHS | config.py | 500 | Number of training epochs |
| TRIPLET_MARGIN | config.py | 0.5 | Triplet loss margin |
| MAX_REPRESENTATIVE_IMAGES | config.py | 50 | Max fullbody images per deer |
| OLD_PART_SAMPLE_COUNT | config.py | 30 | Old deer part samples |
| NUM_WORKERS | config.py | 2 | DataLoader workers |
| FEATURE_DIM | config.py | 128 | Feature vector dimension |

---

## 10. Output Files

### 10.1 CSV Files

#### identification_log.csv

**Location**: `Main/identification_log.csv`

**Purpose**: Log identification results per image group

**Fields**:
| Column | Type | Description |
|--------|------|-------------|
| load_version | VARCHAR | Model version used |
| video_name | VARCHAR | Source video name |
| group_name | VARCHAR | Image group folder name |
| final_decision | VARCHAR | Final identification result |
| top_voted_id(s) | VARCHAR | Most voted individual ID(s) |
| top_vote_count | INT | Number of votes for top ID |
| unknown_count | INT | Number of unknown votes |
| total_images | INT | Total images processed |
| is_ai_correct | INT/NA | 1 if AI correct, 0 if wrong, N/A if no user input |

**Example**:
```
load_version,video_name,group_name,final_decision,top_voted_id(s),top_vote_count,unknown_count,total_images,is_ai_correct
,deer_sample_video,group_1_filtered,deer10,deer10,8,1,10,1
,deer_sample_video,group_2_filtered,deer5,deer5,7,3,10,0
```

#### tracking_evaluation.csv

**Location**: `Main/tracking_evaluation.csv`

**Purpose**: Track tracking performance metrics

**Fields**:
| Column | Type | Description |
|--------|------|-------------|
| load_version | VARCHAR | Model version used |
| 動画名 | VARCHAR | Video name |
| 動画時間(秒) | FLOAT | Video duration in seconds |
| ID生成数 | INT | Number of unique IDs generated |
| IDスイッチ回数(手動) | INT | Manual ID switch count (user input) |

### 10.2 Video Output Files

#### output_reid_tracked.mp4

**Location**: `Main/output_reid_tracked.mp4`

**Purpose**: Video with bounding boxes and tracking IDs

**Features**:
- Bounding boxes around detected deer
- Unique ID labels for each deer
- Color: Orange (BGR: 0, 165, 255)
- ID text above each bounding box

**Format**:
- Codec: mp4v (H.264)
- Resolution: Same as input video
- FPS: Same as input video

#### trajectory_animation.mp4

**Location**: `grouped_output/{video_name}/trajectory_animation.mp4`

**Purpose**: Animated visualization of deer trajectories

**Features**:
- Frame-by-frame trajectory plot
- Color-coded by unique ID
- Star marker (★) for start position
- Pentagon marker (⬠) for current position
- Grid overlay
- Legend showing IDs

### 10.3 Image Output

#### Grouped Images

**Location**: `grouped_output/{video_name}/`

**Structure**:
```
grouped_output/
└── {video_name}/
    ├── all_extracted_images/
    │   └── group_{id}/
    │       └── uid{track_id}_frame{xxxxx}.png
    │
    └── filtered_images/        # Non-occluded only
        └── group_{id}/
            └── uid{track_id}_frame{xxxxx}.png
```

#### Representative Images

**Location**: `Test_Data/deer_data/{deer_name}/`

**Structure**:
```
deer_data/
└── deer1/
    ├── fullbody/
    │   └── deer1_*.png
    ├── face/
    │   └── deer1_*.png
    └── body/
        └── deer1_*.png
```

---

## 11. Web Interface

### 11.1 Streamlit Application

**File**: `streamlit_app.py`

**Access**: Run with `streamlit run streamlit_app.py`

**Interface Tabs**:

#### Tab 1: Video Upload

**Features**:
- File uploader (mp4, avi, mov)
- Video preview
- Two processing modes:
  - **Dry Run**: Test run without database changes
  - **Real**: Full processing with database updates

**Code**:
```python
with tabs[0]:
    uploaded_file = st.file_uploader("Choose a video file...", 
                                     type=["mp4", "avi", "mov"])
    
    if uploaded_file:
        st.video(video_path)
        
        if st.button("🚀 Start Pipeline (Dry Run)"):
            run_pipeline.run_full_pipeline(video_path, dry_run=True)
        
        if st.button("🔥 Start Pipeline (Real)"):
            run_pipeline.run_full_pipeline(video_path, dry_run=False)
```

#### Tab 2: Webcam Input

**Features**:
- Live 5-second video capture
- Automatic processing after capture
- Progress bar during recording

**Code**:
```python
with tabs[1]:
    if st.button("⏺️ Record & Process (5s)"):
        cap = cv2.VideoCapture(0)
        # Record 5 seconds
        # Process with pipeline
```

#### Tab 3: Results Log

**Features**:
- Display identification_log.csv
- DataFrame view with sorting/filtering

### 11.2 Pipeline Runner

**File**: `Main/run_pipeline.py` (referenced in streamlit_app.py)

**Main Function**:
```python
def run_full_pipeline(video_path, dry_run=False, interactive=False):
    # Step 1: Track and group
    filtered_frames_dir, video_name = track_video_reid.main(
        video_path, 
        interactive=interactive
    )
    
    # Step 2: Identify individuals
    main_processor.main(
        input_dir=filtered_frames_dir,
        video_name=video_name,
        dry_run=dry_run,
        interactive=interactive
    )
```

---

## Appendix A: Quick Reference

### A.1 Running the System

**Main Processing**:
```bash
# Process video
python Main/track_video_reid.py --video path/to/video.mp4

# Identify deer
python Main/main_processor.py
```

**Retraining**:
```bash
# Standard retraining
python retraining/retrain_main.py

# With specific model version
python retraining/retrain_main.py --load_version 4

# Force retraining
python retraining/retrain_main.py --force_retrain

# EWC retraining
python retraining/retrain_main_EWC.py

# Distillation retraining
python retraining/retrain_main_Distillation.py
```

**Web Interface**:
```bash
streamlit run streamlit_app.py
```

### A.2 Key File Locations

| Component | File Path |
|-----------|-----------|
| Main Pipeline | Main/main_processor.py |
| Tracking | Main/track_video_reid.py |
| Identification | Main/Restudy_lib.py |
| Re-ID Model | Main/ATN_model/model.py |
| Detection Model | PartCropper/weights2.pt |
| Retraining | retraining/retrain_main.py |
| Database Config | Main/db_config.py |
| Web App | streamlit_app.py |

---

## Appendix B: Troubleshooting

### B.1 Common Issues

**Issue**: Model not found
```
Solution: Check ATN_MODEL_PATH and PART_CROPPER_MODEL_PATH in config files
```

**Issue**: Database connection failed
```
Solution: Verify MySQL is running and DB_CONFIG in db_config.py is correct
```

**Issue**: Low identification accuracy
```
Solution: Increase representative images, retrain model
```

**Issue**: Too many ID switches in tracking
```
Solution: Adjust tracking parameters (track_thresh, match_thresh)
```

---

*Document Version: 1.0*
*Last Updated: 2024*
*Project: Deer Re-Identification System*
