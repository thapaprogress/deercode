# WildGuard AI - Code Updates & Development Plan

**Project:** Autonomous Deer Identification & Tracking System  
**Version:** 2.0  
**Last Updated:** March 2026

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [System Architecture Overview](#2-system-architecture-overview)
3. [Critical Issues & Fixes](#3-critical-issues--fixes)
4. [Code Quality Improvements](#4-code-quality-improvements)
5. [Performance Optimizations](#5-performance-optimizations)
6. [Feature Enhancements](#6-feature-enhancements)
7. [Streamlit Web UI Development](#7-streamlit-web-ui-development)
8. [Real-time Tracking Implementation](#8-real-time-tracking-implementation)
9. [Testing & Deployment](#9-testing--deployment)
10. [Implementation Roadmap](#10-implementation-roadmap)

---

## 1. Executive Summary

This document outlines the comprehensive development plan for the WildGuard AI system - an autonomous deer identification and tracking platform. The plan addresses technical debt, performance optimization, new feature development, and web interface enhancements.

### Current System Capabilities
- Video-based deer detection using YOLOX
- Individual re-identification using ATN (Attribute-Top Network) model
- BYTETracker for multi-object tracking
- MySQL database for storing individual profiles
- Incremental learning for model retraining

### Key Challenges
- Limited real-time processing capabilities
- Basic web interface without visualization
- No live tracking dashboard
- Configuration management issues

---

## 2. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     WildGuard AI System                         │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐ │
│  │   Video      │   │   Detection  │   │   Tracking           │ │
│  │   Input      │──▶│   (YOLOX)    │──▶│   (BYTETracker)      │ │
│  └──────────────┘   └──────────────┘   └──────────────────────┘ │
│                                                  │               │
│                                                  ▼               │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐ │
│  │   Database   │◀──│   Re-ID      │◀──│   Feature Extraction │ │
│  │   (MySQL)   │   │   (ATN)       │   │   (Part Cropper)     │ │
│  └──────────────┘   └──────────────┘   └──────────────────────┘ │
│                                                  │               │
│                                                  ▼               │
│  ┌──────────────────────────────────────────────────────────────┐│
│  │                    Streamlit Web UI                          ││
│  │   • Video Upload    • Live Tracking    • Analytics Dashboard││
│  └──────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

### Component Details

| Component | Technology | Purpose |
|-----------|------------|---------|
| Detection | YOLOX | Object detection for deer localization |
| Tracking | BYTETracker | Multi-object tracking with ID assignment |
| Re-ID | ATN Model | Individual identification via feature vectors |
| Database | MySQL | Persistent storage of individuals and sightings |
| Web UI | Streamlit | User interface for system interaction |
| Retraining | PyTorch | Incremental learning for model improvement |

---

## 3. Critical Issues & Fixes

### 3.1 Duplicate Configuration Variables

**Location:** `Main/main_processor.py`  
**Issue:** `DIVERSITY_THRESHOLD` defined multiple times with different values

```python
# Line 33: DIVERSITY_THRESHOLD = 0.7
# Line 243: DIVERSITY_THRESHOLD = 0.4 (Case A)
# Line 302: DIVERSITY_THRESHOLD = 0.7 (Case B)
```

**Solution:** Create centralized configuration management

```python
# config/settings.py
from dataclasses import dataclass
from pathlib import Path

@dataclass
class ProcessingConfig:
    """Configuration for deer identification processing"""
    reid_distance_threshold: float = 0.6
    identification_threshold: float = 0.7
    diversity_threshold_known: float = 0.4
    diversity_threshold_new: float = 0.7
    max_representative_images: int = 50
```

### 3.2 Relative Path Dependencies

**Location:** Multiple files  
**Issue:** Hardcoded relative paths cause failures when run from different directories

```python
# Current (Problematic)
ATN_MODEL_PATH = "ATN_model/model_final.pth"
DATABASE_ROOT_DIR = "../Test_Data/deer_data"
```

**Solution:** Use absolute paths based on project root

```python
# config/paths.py
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

class Paths:
    BASE_DIR = PROJECT_ROOT
    ATN_MODEL = BASE_DIR / "Main" / "ATN_model" / "model_final.pth"
    PART_CROPPER = BASE_DIR / "PartCropper" / "weights1.pt"
    DATABASE_ROOT = BASE_DIR / "Test_Data" / "deer_data"
    OUTPUT_DIR = BASE_DIR / "output"
    LOGS_DIR = BASE_DIR / "logs"
```

### 3.3 Global Variable Usage

**Location:** `Main/main_processor.py`  
**Issue:** Global variables for gallery state

```python
GALLERY_FEATURES = None
GALLERY_LABELS = None
GALLERY_STATS = None
```

**Solution:** Use class-based state management

```python
class GalleryManager:
    def __init__(self):
        self.features = None
        self.labels = None
        self.stats = None
    
    def load_from_db(self, cursor):
        """Load gallery from database"""
        # Implementation
        pass
    
    def reload(self):
        """Reload gallery data"""
        pass
```

---

## 4. Code Quality Improvements

### 4.1 Type Annotations

Add comprehensive type hints throughout the codebase:

```python
# Before
def get_feature_vector(image_pil):
    return feature.cpu().numpy().flatten()

# After
from PIL import Image
import numpy as np
from typing import List, Tuple, Optional

def get_feature_vector(image_pil: Image.Image) -> np.ndarray:
    """Extract 128-dimensional feature vector from deer image.
    
    Args:
        image_pil: Input deer image as PIL Image
        
    Returns:
        Normalized feature vector as numpy array
    """
    ...
```

### 4.2 Error Handling

Implement custom exception hierarchy:

```python
class WildGuardError(Exception):
    """Base exception for WildGuard AI system"""
    pass

class ModelLoadError(WildGuardError):
    """Raised when model loading fails"""
    pass

class DatabaseError(WildGuardError):
    """Raised when database operation fails"""
    pass

class TrackingError(WildGuardError):
    """Raised when tracking operation fails"""
    pass

class IdentificationError(WildGuardError):
    """Raised when identification fails"""
    pass
```

### 4.3 Logging System

Implement structured logging:

```python
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

def setup_logging(log_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Setup comprehensive logging system"""
    
    logger = logging.getLogger("wildguard")
    logger.setLevel(level)
    
    # Console handler
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    
    # File handler (rotating, max 10MB, keep 5 backups)
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_dir / "wildguard.log",
        maxBytes=10_000_000,
        backupCount=5
    )
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s | %(name)s | %(levelname)-8s | %(funcName)s:%(lineno)d | %(message)s'
    ))
    
    logger.addHandler(console)
    logger.addHandler(file_handler)
    
    return logger
```

---

## 5. Performance Optimizations

### 5.1 Feature Caching

Implement LRU cache for feature extraction:

```python
from functools import lru_cache
import hashlib
from pathlib import Path

class FeatureCache:
    def __init__(self, max_size: int = 1000):
        self.cache = {}
        self.max_size = max_size
    
    def _compute_hash(self, path: str) -> str:
        """Compute hash for image path"""
        return hashlib.md5(path.encode()).hexdigest()
    
    def get(self, image_path: str) -> Optional[np.ndarray]:
        """Retrieve cached feature"""
        key = self._compute_hash(image_path)
        return self.cache.get(key)
    
    def put(self, image_path: str, feature: np.ndarray):
        """Store feature in cache"""
        if len(self.cache) >= self.max_size:
            # Remove oldest entry
            self.cache.pop(next(iter(self.cache)))
        key = self._compute_hash(image_path)
        self.cache[key] = feature
```

### 5.2 Batch Processing

Process multiple images efficiently:

```python
from torch.utils.data import DataLoader, Dataset
from typing import List

class DeerImageDataset(Dataset):
    def __init__(self, image_paths: List[Path], transform):
        self.image_paths = image_paths
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img), str(self.image_paths[idx])

def extract_features_batch(
    image_paths: List[Path],
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 32
) -> Tuple[np.ndarray, List[str]]:
    """Extract features for multiple images efficiently"""
    
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    
    dataset = DeerImageDataset(image_paths, transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    features = []
    paths = []
    
    model.eval()
    with torch.no_grad():
        for batch_images, batch_paths in dataloader:
            batch_images = batch_images.to(device)
            batch_features = model(batch_images)
            features.append(batch_features.cpu().numpy())
            paths.extend(batch_paths)
    
    return np.vstack(features), paths
```

### 5.3 Database Connection Pooling

Optimize database connections:

```python
from mysql.connector import pooling
from contextlib import contextmanager

class DatabasePool:
    _pool = None
    
    @classmethod
    def initialize(cls, config: dict, pool_size: int = 5):
        """Initialize connection pool"""
        cls._pool = pooling.MySQLConnectionPool(
            pool_name="wildguard_pool",
            pool_size=pool_size,
            **config
        )
    
    @classmethod
    @contextmanager
    def get_connection(cls):
        """Get database connection from pool"""
        conn = cls._pool.get_connection()
        try:
            yield conn
        finally:
            conn.close()
    
    @classmethod
    @contextmanager
    def get_cursor(cls, dictionary: bool = True):
        """Get cursor with automatic commit/rollback"""
        with cls.get_connection() as conn:
            cursor = conn.cursor(dictionary=dictionary)
            try:
                yield cursor
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
```

---

## 6. Feature Enhancements

### 6.1 Adaptive Thresholds

Implement self-adjusting thresholds based on accuracy:

```python
class AdaptiveThreshold:
    def __init__(
        self,
        initial: float = 0.6,
        min_val: float = 0.3,
        max_val: float = 0.9,
        window_size: int = 10
    ):
        self.threshold = initial
        self.min_threshold = min_val
        self.max_threshold = max_val
        self.accuracy_history: List[bool] = []
        self.window_size = window_size
    
    def update(self, is_correct: bool):
        """Update threshold based on accuracy"""
        self.accuracy_history.append(is_correct)
        
        if len(self.accuracy_history) >= self.window_size:
            recent_accuracy = sum(
                self.accuracy_history[-self.window_size:]
            ) / self.window_size
            
            if recent_accuracy > 0.9:
                self.threshold = min(
                    self.threshold + 0.05,
                    self.max_threshold
                )
            elif recent_accuracy < 0.5:
                self.threshold = max(
                    self.threshold - 0.05,
                    self.min_threshold
                )
    
    @property
    def current(self) -> float:
        return self.threshold
```

### 6.2 Multi-model Ensemble

Combine multiple models for better accuracy:

```python
class EnsembleReID:
    def __init__(self, models: List[torch.nn.Module], weights: List[float] = None):
        self.models = models
        self.weights = weights or [1.0] * len(models)
    
    def predict(self, image_pil: Image.Image) -> np.ndarray:
        """Get ensemble prediction"""
        features = []
        
        for model in self.models:
            feat = extract_feature(model, image_pil)
            features.append(feat)
        
        # Weighted average
        total_weight = sum(self.weights)
        weighted_feat = sum(
            f * w for f, w in zip(features, self.weights)
        ) / total_weight
        
        return weighted_feat
```

### 6.3 Trajectory Analysis

Implement trajectory-based re-identification:

```python
from collections import deque
from dataclasses import dataclass

@dataclass
class TrajectoryPoint:
    frame_id: int
    x: float
    y: float
    confidence: float

class TrajectoryTracker:
    def __init__(self, max_length: int = 30):
        self.trajectories: Dict[int, deque] = {}
        self.max_length = max_length
    
    def update(self, track_id: int, point: TrajectoryPoint):
        """Update trajectory for a track"""
        if track_id not in self.trajectories:
            self.trajectories[track_id] = deque(maxlen=self.max_length)
        self.trajectories[track_id].append(point)
    
    def get_trajectory(self, track_id: int) -> List[TrajectoryPoint]:
        """Get full trajectory for a track"""
        return list(self.trajectories.get(track_id, []))
    
    def compute_similarity(
        self,
        traj1: List[TrajectoryPoint],
        traj2: List[TrajectoryPoint]
    ) -> float:
        """Compute trajectory similarity using DTW or Euclidean distance"""
        # Implementation
        pass
```

---

## 7. Streamlit Web UI Development

### 7.1 Enhanced UI Structure

```python
# streamlit_app.py
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import time

st.set_page_config(
    page_title="WildGuard AI - Dashboard",
    page_icon="🦌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main { background-color: #0e1117 }
    .stTabs { background-color: #1e2129 }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #4CAF50;
    }
    .tracking-overlay {
        position: relative;
        display: inline-block;
    }
    </style>
    """, unsafe_allow_html=True)

# Main Navigation
tabs = st.tabs([
    "🎯 Dashboard",
    "📁 Video Processing",
    "📹 Live Tracking",
    "👥 Individual Database",
    "📊 Analytics",
    "⚙️ Settings"
])

with tabs[0]:  # Dashboard
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Individuals", "24", "+2 this week")
    with col2:
        st.metric("Total Sightings", "1,247", "+45 today")
    with col3:
        st.metric("Active Trackers", "3", "Running")
    with col4:
        st.metric("Model Accuracy", "94.2%", "+1.3%")

with tabs[1]:  # Video Processing
    st.header("Video Processing Pipeline")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload video file",
            type=["mp4", "avi", "mov", "mkv"]
        )
        
        if uploaded_file:
            # Save to temp
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            
            # Video preview
            st.video(video_path)
            
            # Processing options
            with st.expander("Processing Options"):
                dry_run = st.checkbox("Dry Run Mode", value=False)
                save_viz = st.checkbox("Save Visualization", value=True)
                model_version = st.selectbox(
                    "Model Version",
                    ["Latest", "v1", "v2", "v3"]
                )
            
            if st.button("🚀 Start Processing", type="primary"):
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("Stage 1: Detection & Tracking...")
                progress_bar.progress(25)
                
                # Run pipeline
                run_pipeline.run_full_pipeline(
                    video_path,
                    dry_run=dry_run,
                    interactive=False
                )
                
                progress_bar.progress(100)
                status_text.text("Processing Complete!")
                
                st.success("Video processing completed successfully!")
    
    with col2:
        st.subheader("Recent Processing Jobs")
        st.info("No recent jobs")

with tabs[2]:  # Live Tracking
    st.header("Real-time Deer Tracking")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Webcam feed placeholder
        video_placeholder = st.empty()
        
        if st.button("Start Camera"):
            cap = cv2.VideoCapture(0)
            
            frame_placeholder = st.empty()
            tracker_placeholder = st.empty()
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                detections = detect_deer(frame)
                tracks = tracker.update(detections, frame, frame_id)
                
                # Visualize
                frame_viz = visualize_tracking(
                    frame,
                    tracks,
                    show_ids=True,
                    show_confidence=True
                )
                
                # Convert for display
                frame_rgb = cv2.cvtColor(frame_viz, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(
                    frame_rgb,
                    caption=f"Frame {frame_id}",
                    use_column_width=True
                )
                
                # Update stats
                tracker_placeholder.write(f"Active tracks: {len(tracks)}")
                
                time.sleep(0.03)  # ~30 FPS
            
            cap.release()
    
    with col2:
        st.subheader("Live Statistics")
        st.metric("Active Deer", "0")
        st.metric("Total Detections", "0")
        st.metric("Tracking FPS", "0")

with tabs[3]:  # Individual Database
    st.header("Individual Database")
    
    # Database table view
    import pandas as pd
    
    # Query individuals
    conn = get_db_connection()
    df = pd.read_sql("SELECT * FROM individuals", conn)
    conn.close()
    
    # Display with search
    search_term = st.text_input("Search individuals", "")
    if search_term:
        df = df[df['name'].str.contains(search_term, case=False)]
    
    st.dataframe(
        df,
        use_container_width=True,
        column_config={
            "name": "Individual ID",
            "created_at": "First Seen",
            "sighting_count": "Sightings"
        }
    )

with tabs[4]:  # Analytics
    st.header("Analytics Dashboard")
    
    # Charts placeholder
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sightings Over Time")
        # Placeholder for chart
        st.line_chart([1, 2, 3, 4, 5])
    
    with col2:
        st.subheader("Individual Distribution")
        st.bar_chart([5, 10, 8, 12, 6])

with tabs[5]:  # Settings
    st.header("System Settings")
    
    st.subheader("Detection Settings")
    st.slider("Confidence Threshold", 0.0, 1.0, 0.5)
    st.slider("IOU Threshold", 0.0, 1.0, 0.4)
    
    st.subheader("Tracking Settings")
    st.slider("Track Buffer", 10, 500, 300)
    st.slider("Max Age", 10, 200, 30)
    
    st.subheader("Re-ID Settings")
    st.slider("Re-ID Distance Threshold", 0.0, 1.0, 0.6)
    st.slider("Identification Threshold", 0.0, 1.0, 0.7)
```

### 7.2 Real-time Tracking Visualization

```python
def visualize_tracking(
    frame: np.ndarray,
    tracks: List,
    show_ids: bool = True,
    show_confidence: bool = True,
    show_trajectory: bool = True
) -> np.ndarray:
    """Visualize tracking results on frame
    
    Args:
        frame: Input frame
        tracks: List of active tracks
        show_ids: Show track IDs
        show_confidence: Show confidence scores
        show_trajectory: Show trajectory lines
    
    Returns:
        Visualized frame
    """
    from Main.TrackingSystem.yolox.utils.visualize import get_color, plot_tracking
    
    # Convert to correct format
    im = np.ascontiguousarray(np.copy(frame))
    
    # Prepare data for visualization
    tlwhs = []
    obj_ids = []
    scores = []
    
    for track in tracks:
        if track.is_activated:
            tlwh = track.tlwh
            tlwhs.append(tlwh)
            obj_ids.append(track.unique_id)
            scores.append(track.score)
    
    if tlwhs:
        # Use the existing visualization function
        im = plot_tracking(
            im,
            tlwhs,
            obj_ids,
            scores=scores if show_confidence else None,
            frame_id=0,
            fps=30.0
        )
    
    return im
```

---

## 8. Real-time Tracking Implementation

### 8.1 Webcam Tracking Pipeline

```python
import cv2
import threading
import queue
from dataclasses import dataclass

@dataclass
class TrackingFrame:
    frame_id: int
    frame: np.ndarray
    timestamp: float
    detections: List = None
    tracks: List = None

class RealtimeTracker:
    def __init__(
        self,
        detection_model_path: str,
        reid_model_path: str,
        device: str = "cuda"
    ):
        self.device = device
        
        # Initialize models
        self.detector = YOLO(detection_model_path)
        self.reid_model = load_model(reid_model_path, device)
        self.tracker = BYTETracker(Args())
        
        # Threading
        self.frame_queue = queue.Queue(maxsize=30)
        self.result_queue = queue.Queue(maxsize=30)
        self.running = False
        self.frame_id = 0
    
    def start(self, camera_id: int = 0):
        """Start real-time tracking"""
        self.running = True
        
        # Capture thread
        capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(camera_id,)
        )
        capture_thread.daemon = True
        capture_thread.start()
        
        # Processing thread
        process_thread = threading.Thread(
            target=self._process_loop
        )
        process_thread.daemon = True
        process_thread.start()
        
        return capture_thread, process_thread
    
    def _capture_loop(self, camera_id: int):
        """Continuously capture frames"""
        cap = cv2.VideoCapture(camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue
            
            tracking_frame = TrackingFrame(
                frame_id=self.frame_id,
                frame=frame,
                timestamp=time.time()
            )
            self.frame_id += 1
            
            try:
                self.frame_queue.put(tracking_frame, timeout=1)
            except queue.Full:
                pass
        
        cap.release()
    
    def _process_loop(self):
        """Process frames in real-time"""
        while self.running:
            try:
                frame_data = self.frame_queue.get(timeout=1)
            except queue.Empty:
                continue
            
            # Detection
            results = self.detector(frame_data.frame)
            detections = self._parse_detections(results)
            
            # Tracking
            online_targets = self.tracker.update(
                detections,
                frame_data.frame.shape[:2][::-1],
                frame_data.frame.shape[:2][::-1]
            )
            
            frame_data.detections = detections
            frame_data.tracks = online_targets
            
            try:
                self.result_queue.put(frame_data, timeout=0.1)
            except queue.Full:
                pass
    
    def _parse_detections(self, results):
        """Parse YOLO detection results"""
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                
                if conf > 0.4:  # Detection threshold
                    detections.append([
                        x1, y1, x2, y2, conf
                    ])
        
        return np.array(detections) if detections else np.array([])
    
    def get_result(self, timeout: float = 0.1) -> TrackingFrame:
        """Get processed frame result"""
        return self.result_queue.get(timeout=timeout)
    
    def stop(self):
        """Stop tracking"""
        self.running = False
```

### 8.2 WebSocket Streaming

```python
# For web-based real-time display
import asyncio
import websockets

async def stream_tracking(websocket, tracker):
    """Stream tracking results via WebSocket"""
    while True:
        try:
            frame_data = tracker.get_result(timeout=1)
            
            # Encode frame
            _, buffer = cv2.imencode(
                '.jpg',
                frame_data.frame,
                [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            
            # Prepare data
            data = {
                'frame': base64.b64encode(buffer).decode('utf-8'),
                'tracks': [
                    {
                        'id': t.unique_id,
                        'bbox': t.tlwh.tolist(),
                        'confidence': t.score
                    }
                    for t in frame_data.tracks
                ],
                'frame_id': frame_data.frame_id
            }
            
            await websocket.send(json.dumps(data))
            
        except queue.Empty:
            await asyncio.sleep(0.01)
        except Exception as e:
            print(f"Stream error: {e}")
            break
```

---

## 9. Testing & Deployment

### 9.1 Unit Tests

```python
# tests/test_identification.py
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from PIL import Image

class TestFeatureExtraction:
    def test_feature_shape(self):
        """Test feature vector shape"""
        with patch('Main.Restudy_lib.ATN_MODEL') as mock:
            mock.return_value = Mock(return_value=torch.ones(1, 128))
            result = get_feature_vector(Image.new('RGB', (64, 64)))
            assert result.shape == (128,)
    
    def test_feature_normalized(self):
        """Test feature normalization"""
        # Implementation
        pass

class TestIdentification:
    def test_unknown_for_empty_gallery(self):
        """Test identification with empty gallery"""
        result = identify_individual(
            Image.new('RGB', (64, 64)),
            None, [], None, 0.6
        )
        assert result['result_label'] == 'unknown'

class TestTracking:
    def test_byte_tracker_update(self):
        """Test tracker update"""
        tracker = BYTETracker(Args())
        detections = np.array([
            [100, 100, 200, 200, 0.9]
        ])
        tracks = tracker.update(
            detections,
            (1920, 1080),
            (1920, 1080)
        )
        assert len(tracks) > 0
```

### 9.2 CI/CD Pipeline

```yaml
# .github/workflows/test.yml
name: Test Suite

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Run tests
        run: |
          pytest tests/ -v --cov=Main
      
      - name: Upload coverage
        uses: codecov/codecov-action@v3
```

---

## 10. Implementation Roadmap

### Phase 1: Foundation (Week 1-2)
| Task | Priority | Status |
|------|----------|--------|
| Configuration Management System | Critical | ⬜ |
| Path Refactoring | Critical | ⬜ |
| Logging System | High | ⬜ |
| Custom Exception Classes | High | ⬜ |

### Phase 2: Performance (Week 3-4)
| Task | Priority | Status |
|------|----------|--------|
| Feature Caching | High | ⬜ |
| Batch Processing | High | ⬜ |
| Database Connection Pooling | Medium | ⬜ |
| Multi-threaded Image Saving | Medium | ⬜ |

### Phase 3: Web UI (Week 5-6)
| Task | Priority | Status |
|------|----------|--------|
| Dashboard Design | Critical | ⬜ |
| Video Upload & Processing | Critical | ⬜ |
| Individual Database View | High | ⬜ |
| Analytics Charts | Medium | ⬜ |
| Settings Panel | Medium | ⬜ |

### Phase 4: Real-time Tracking (Week 7-8)
| Task | Priority | Status |
|------|----------|--------|
| Webcam Integration | Critical | ⬜ |
| Real-time Detection | Critical | ⬜ |
| Live Tracking Visualization | Critical | ⬜ |
| WebSocket Streaming | High | ⬜ |

### Phase 5: Testing & Polish (Week 9-10)
| Task | Priority | Status |
|------|----------|--------|
| Unit Tests | High | ⬜ |
| Integration Tests | High | ⬜ |
| Performance Testing | Medium | ⬜ |
| Documentation | Medium | ⬜ |
| Bug Fixes | High | ⬜ |

---

## Appendix A: Configuration Reference

```python
# Complete configuration structure
CONFIG = {
    "paths": {
        "base_dir": "D:/New folder/gautam_lab/gautam_lab",
        "atn_model": "Main/ATN_model/model_final.pth",
        "part_cropper": "PartCropper/weights2.pt",
        "detection_model": "Main/TrackingSystem/yolox/weights/",
        "database": {
            "host": "localhost",
            "port": 3306,
            "user": "root",
            "password": "",
            "database": "wildguard_deer"
        }
    },
    "detection": {
        "confidence_threshold": 0.4,
        "iou_threshold": 0.5,
        "device": "cuda"
    },
    "tracking": {
        "track_thresh": 0.4,
        "track_buffer": 300,
        "match_thresh": 0.7,
        "max_time_lost": 30
    },
    "identification": {
        "reid_distance_threshold": 0.6,
        "identification_threshold": 0.7,
        "diversity_threshold_known": 0.4,
        "diversity_threshold_new": 0.7,
        "max_representative_images": 50
    },
    "processing": {
        "process_interval_seconds": 0.5,
        "save_cropped_images": True,
        "save_visualization": True
    }
}
```

---

## Appendix B: API Reference

### Core Functions

| Function | Parameters | Returns | Description |
|----------|------------|---------|-------------|
| `run_full_pipeline()` | video_path, load_version, dry_run | dict | Execute full processing pipeline |
| `identify_individual()` | image, gallery_features, gallery_labels, gallery_stats, threshold | dict | Identify deer in image |
| `extract_feature()` | image_pil | np.ndarray | Extract 128-dim feature vector |
| `detect_deer()` | frame | np.ndarray | Detect deer in frame |
| `update_tracker()` | detections, frame, frame_id | List[Track] | Update tracking |

### Database Schema

```sql
-- Individuals table
CREATE TABLE individuals (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) UNIQUE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    model_version INT DEFAULT 0
);

-- Images table
CREATE TABLE images (
    id INT AUTO_INCREMENT PRIMARY KEY,
    individual_id INT NOT NULL,
    file_path VARCHAR(500) NOT NULL,
    part_type ENUM('fullbody', 'face', 'body') DEFAULT 'fullbody',
    video_name VARCHAR(200),
    frame_number INT,
    is_augmented BOOLEAN DEFAULT FALSE,
    is_representative BOOLEAN DEFAULT FALSE,
    captured_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (individual_id) REFERENCES individuals(id)
);

-- Sightings table
CREATE TABLE sightings (
    id INT AUTO_INCREMENT PRIMARY KEY,
    individual_id INT NOT NULL,
    video_name VARCHAR(200),
    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    confidence_score FLOAT,
    bbox_x1 INT, bbox_y1 INT, bbox_x2 INT, bbox_y2 INT,
    FOREIGN KEY (individual_id) REFERENCES individuals(id)
);
```

---

**Document Version:** 2.0  
**Last Updated:** March 2026  
**Author:** WildGuard AI Development Team  
**Status:** Active Development
