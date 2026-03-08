# WildGuard AI - Integration Planning Document

**Project:** Deer Identification & Tracking System Integration  
**Version:** 1.0  
**Date:** March 2026

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [MySQL Database Design (XAMPP)](#2-mysql-database-design-xampp)
3. [API Architecture](#3-api-architecture)
4. [Integration Approaches](#4-integration-approaches)
5. [Mobile App Backend Integration](#5-mobile-app-backend-integration)
6. [Web Dashboard API](#6-web-dashboard-api)
7. [Cloud Deployment Options](#7-cloud-deployment-options)
8. [Security Implementation](#8-security-implementation)
9. [Implementation Roadmap](#9-implementation-roadmap)

---

## 1. Executive Summary

This document outlines the comprehensive integration plan for the WildGuard AI system, including:

- **MySQL Database**: Complete schema design using XAMPP
- **REST API**: Multiple API approaches for different use cases
- **Mobile Backend**: Integration with mobile application
- **Web Dashboard**: API endpoints for real-time monitoring
- **Cloud Deployment**: Scalable architecture options

### System Components

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        WILGUARD AI SYSTEM ARCHITECTURE                       │
└─────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
    │   Mobile    │     │   Web       │     │   Desktop   App       │   │
    │     │   Dashboard │     │   Client    │
    └──────┬──────┘     └──────┬──────┘     └──────┬──────┘
           │                   │                   │
           └───────────────────┼───────────────────┘
                               │
                               ▼
                   ┌─────────────────────┐
                   │    REST API         │
                   │    (Flask/FastAPI)  │
                   └──────────┬──────────┘
                              │
         ┌────────────────────┼────────────────────┐
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  MySQL (XAMPP) │  │  File Storage   │  │  ML Pipeline    │
│  - deer_       │  │  - Images       │  │  - Detection    │
│    identification│  │  - Models       │  │  - Tracking     │
│    _db          │  │  - Logs         │  │  - Re-ID        │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

---

## 2. MySQL Database Design (XAMPP)

### 2.1 Database Overview

The database is designed to support:
- Individual deer profile management
- Sighting/encounter tracking
- Image storage and retrieval
- Model versioning
- User management
- Analytics and reporting

### 2.2 Complete Schema

```sql
-- ============================================================
-- WILGUARD AI DATABASE SCHEMA
-- Database: deer_identification_db
-- Host: localhost (XAMPP MySQL)
-- ============================================================

-- Enable foreign key constraints
SET FOREIGN_KEY_CHECKS = 1;

-- ============================================================
-- TABLE: individuals
-- Stores registered deer individuals
-- ============================================================
CREATE TABLE IF NOT EXISTS individuals (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) UNIQUE NOT NULL COMMENT 'Unique deer identifier (e.g., deer_001)',
    nickname VARCHAR(255) COMMENT 'Optional friendly name',
    species VARCHAR(50) DEFAULT 'sika_deer' COMMENT 'Species type',
    sex ENUM('unknown', 'male', 'female') DEFAULT 'unknown',
    age_class ENUM('unknown', 'fawn', 'yearling', 'adult', 'senior') DEFAULT 'unknown',
    
    -- Location info
    first_seen_location VARCHAR(500) COMMENT 'GPS coordinates or location name',
    first_seen_lat DECIMAL(10, 8),
    first_seen_lng DECIMAL(11, 8),
    typical_location VARCHAR(500) COMMENT 'Regular sighting location',
    
    -- Statistics
    sighting_count INT DEFAULT 0 COMMENT 'Total number of sightings',
    image_count INT DEFAULT 0 COMMENT 'Total images stored',
    representative_image_id INT NULL COMMENT 'FK to images table',
    
    -- Model info
    model_version INT DEFAULT 0 COMMENT 'Model version when first registered',
    features_vector LONGTEXT COMMENT 'JSON encoded feature vector for quick comparison',
    
    -- Status
    is_active BOOLEAN DEFAULT TRUE COMMENT 'Whether individual is actively tracked',
    is_verified BOOLEAN DEFAULT FALSE COMMENT 'Manual verification status',
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    last_seen_at TIMESTAMP NULL,
    
    -- Notes
    notes TEXT COMMENT 'Additional observations',
    
    INDEX idx_name (name),
    INDEX idx_created_at (created_at),
    INDEX idx_last_seen (last_seen_at),
    INDEX idx_is_active (is_active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Registered deer individuals';

-- ============================================================
-- TABLE: images
-- Stores all captured deer images
-- ============================================================
CREATE TABLE IF NOT EXISTS images (
    id INT AUTO_INCREMENT PRIMARY KEY,
    individual_id INT NULL COMMENT 'FK to individuals (NULL for unknown)',
    
    -- File paths
    file_path VARCHAR(500) NOT NULL COMMENT 'Full path to image',
    relative_path VARCHAR(255) NOT NULL COMMENT 'Relative path for web access',
    thumbnail_path VARCHAR(255) COMMENT 'Path to thumbnail version',
    
    -- Image metadata
    original_filename VARCHAR(255),
    file_size INT COMMENT 'File size in bytes',
    width INT COMMENT 'Image width in pixels',
    height INT COMMENT 'Image height in pixels',
    format VARCHAR(20) DEFAULT 'jpg',
    
    -- Capture info
    capture_source ENUM('video', 'mobile_app', 'webcam', 'api', 'manual') DEFAULT 'video',
    captured_at TIMESTAMP NULL COMMENT 'When image was captured',
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Part type (for multi-part detection)
    part_type ENUM('fullbody', 'face', 'body', 'left_antler', 'right_antler', 'composite') DEFAULT 'fullbody',
    
    -- Quality flags
    is_representative BOOLEAN DEFAULT FALSE COMMENT 'Used as gallery representative',
    is_augmented BOOLEAN DEFAULT FALSE COMMENT 'Generated through augmentation',
    quality_score DECIMAL(4, 2) COMMENT 'Auto-calculated quality 0-1',
    
    -- Video info (if from video)
    video_name VARCHAR(200) COMMENT 'Source video name',
    frame_number INT COMMENT 'Frame number if from video',
    
    -- Processing status
    processed_at TIMESTAMP NULL COMMENT 'When ML processing completed',
    feature_extracted BOOLEAN DEFAULT FALSE,
    
    -- Bounding box (if cropped)
    bbox_x1 INT,
    bbox_y1 INT,
    bbox_x2 INT,
    bbox_y2 INT,
    
    -- Feature vector storage
    feature_vector LONGTEXT COMMENT 'JSON encoded 128-dim feature vector',
    
    -- Location
    latitude DECIMAL(10, 8),
    longitude DECIMAL(11, 8),
    location_name VARCHAR(255),
    
    -- Source info
    captured_by VARCHAR(100) COMMENT 'User ID or device ID',
    device_info VARCHAR(255) COMMENT 'Device model/version',
    
    -- Notes
    notes TEXT,
    
    FOREIGN KEY (individual_id) REFERENCES individuals(id) ON DELETE SET NULL,
    
    INDEX idx_individual (individual_id),
    INDEX idx_captured_at (captured_at),
    INDEX idx_is_representative (is_representative),
    INDEX idx_processed (processed_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Deer images storage';

-- ============================================================
-- TABLE: sightings
-- Records of deer encounters/observations
-- ============================================================
CREATE TABLE IF NOT EXISTS sightings (
    id INT AUTO_INCREMENT PRIMARY KEY,
    individual_id INT NOT NULL COMMENT 'FK to individuals',
    video_id INT NULL COMMENT 'FK to videos table',
    
    -- Time info
    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP NULL,
    duration_seconds INT COMMENT 'Duration of observation',
    
    -- Location
    latitude DECIMAL(10, 8),
    longitude DECIMAL(11, 8),
    location_name VARCHAR(255),
    location_accuracy DECIMAL(6, 2) COMMENT 'GPS accuracy in meters',
    
    -- Detection info
    confidence_score DECIMAL(5, 4) COMMENT 'Detection confidence 0-1',
    identification_confidence DECIMAL(5, 4) COMMENT 'Re-ID confidence 0-1',
    
    -- Bounding box (center frame)
    bbox_x1 INT,
    bbox_y1 INT,
    bbox_x2 INT,
    bbox_y2 INT,
    
    -- Tracking info
    track_id VARCHAR(50) COMMENT 'ByteTrack track ID',
    unique_id VARCHAR(50) COMMENT 'Our assigned unique ID',
    frame_start INT COMMENT 'Video frame start',
    frame_end INT COMMENT 'Video frame end',
    
    -- Status
    status ENUM('detected', 'identified', 'confirmed', 'rejected') DEFAULT 'detected',
    
    -- Manual verification
    verified_by VARCHAR(100) COMMENT 'User who verified',
    verified_at TIMESTAMP NULL,
    is_correct BOOLEAN NULL COMMENT 'Manual correction flag',
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    
    FOREIGN KEY (individual_id) REFERENCES individuals(id) ON DELETE CASCADE,
    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE SET NULL,
    
    INDEX idx_individual (individual_id),
    INDEX idx_first_seen (first_seen),
    INDEX idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Deer sighting records';

-- ============================================================
-- TABLE: videos
-- Source video files
-- ============================================================
CREATE TABLE IF NOT EXISTS videos (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(200) UNIQUE NOT NULL COMMENT 'Video identifier',
    original_filename VARCHAR(255),
    
    -- File info
    file_path VARCHAR(500) NOT NULL,
    relative_path VARCHAR(255),
    file_size BIGINT COMMENT 'File size in bytes',
    duration_seconds DECIMAL(10, 2) COMMENT 'Video duration',
    
    -- Video metadata
    width INT,
    height INT,
    fps DECIMAL(6, 2),
    frame_count INT,
    codec VARCHAR(50),
    
    -- Processing status
    status ENUM('pending', 'processing', 'completed', 'failed') DEFAULT 'pending',
    processing_started_at TIMESTAMP NULL,
    processing_completed_at TIMESTAMP NULL,
    
    -- Results
    detection_count INT DEFAULT 0 COMMENT 'Total detections',
    unique_deer_count INT DEFAULT 0 COMMENT 'Unique individuals identified',
    
    -- Source
    source ENUM('upload', 'webcam', 'mobile', 'api') DEFAULT 'upload',
    uploaded_by VARCHAR(100),
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Settings used
    detection_confidence DECIMAL(4, 2) DEFAULT 0.40,
    tracking_enabled BOOLEAN DEFAULT TRUE,
    reid_enabled BOOLEAN DEFAULT TRUE,
    
    -- Output
    output_video_path VARCHAR(500) COMMENT 'Path to processed video with overlay',
    output_folder VARCHAR(500) COMMENT 'Folder with extracted frames',
    
    -- Notes
    notes TEXT,
    
    INDEX idx_name (name),
    INDEX idx_status (status),
    INDEX idx_uploaded_at (uploaded_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Source video files';

-- ============================================================
-- TABLE: model_versions
-- Model version tracking
-- ============================================================
CREATE TABLE IF NOT EXISTS model_versions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    version_number INT UNIQUE NOT NULL COMMENT 'Model version (1, 2, 3...)',
    
    -- Model files
    model_path VARCHAR(500) COMMENT 'Path to model file',
    model_type ENUM('atn', 'yolox', 'ensemble', 'other') DEFAULT 'atn',
    
    -- Training info
    training_data_count INT COMMENT 'Number of images used',
    training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    training_method ENUM('baseline', 'ewc', 'distillation', 'incremental', 'finetune') DEFAULT 'baseline',
    
    -- Performance metrics
    accuracy DECIMAL(5, 4) COMMENT 'Validation accuracy',
    precision_score DECIMAL(5, 4),
    recall_score DECIMAL(5, 4),
    f1_score DECIMAL(5, 4),
    
    -- Status
    is_active BOOLEAN DEFAULT FALSE COMMENT 'Currently deployed',
    is_latest BOOLEAN DEFAULT FALSE COMMENT 'Latest available',
    
    -- Details
    description TEXT COMMENT 'Version notes',
    changelog TEXT,
    
    -- Changes from previous
    added_individuals INT DEFAULT 0 COMMENT 'New individuals in this version',
    removed_individuals INT DEFAULT 0,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    INDEX idx_version (version_number),
    INDEX idx_is_active (is_active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Model version history';

-- ============================================================
-- TABLE: users
-- System users and authentication
-- ============================================================
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    
    -- Profile
    display_name VARCHAR(100),
    role ENUM('admin', 'researcher', 'viewer', 'mobile_user') DEFAULT 'viewer',
    avatar_url VARCHAR(500),
    
    -- Status
    is_active BOOLEAN DEFAULT TRUE,
    last_login TIMESTAMP NULL,
    
    -- API access
    api_key VARCHAR(64) UNIQUE COMMENT 'For mobile/API access',
    api_key_created_at TIMESTAMP NULL,
    api_key_expires_at TIMESTAMP NULL,
    
    -- Preferences
    preferences JSON COMMENT 'User preferences as JSON',
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    
    INDEX idx_username (username),
    INDEX idx_email (email),
    INDEX idx_api_key (api_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='System users';

-- ============================================================
-- TABLE: identification_logs
-- Historical identification results
-- ============================================================
CREATE TABLE IF NOT EXISTS identification_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    
    -- Input info
    video_name VARCHAR(200),
    group_name VARCHAR(100) COMMENT 'Video frame group',
    image_count INT COMMENT 'Images in group',
    
    -- AI decision
    ai_decision VARCHAR(100) COMMENT 'AI identification result',
    top_voted_ids TEXT COMMENT 'Comma-separated top vote-getters',
    top_vote_count INT,
    unknown_count INT COMMENT 'Count identified as unknown',
    
    -- Human verification
    ground_truth VARCHAR(100) COMMENT 'User-provided correct ID',
    is_ai_correct BOOLEAN COMMENT 'Did AI match ground truth?',
    verified_by VARCHAR(100),
    verified_at TIMESTAMP NULL,
    
    -- Model info
    model_version INT,
    
    -- Timestamps
    processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    INDEX idx_video (video_name),
    INDEX idx_ai_decision (ai_decision),
    INDEX idx_processed (processed_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Identification history';

-- ============================================================
-- TABLE: retraining_queue
-- Images pending model retraining
-- ============================================================
CREATE TABLE IF NOT EXISTS retraining_queue (
    id INT AUTO_INCREMENT PRIMARY KEY,
    
    -- Source
    image_id INT NOT NULL COMMENT 'FK to images',
    individual_id INT COMMENT 'If known, FK to individuals',
    capture_source ENUM('mobile', 'video', 'manual', 'api') DEFAULT 'video',
    
    -- Status
    status ENUM('pending', 'processing', 'completed', 'failed', 'skipped') DEFAULT 'pending',
    priority ENUM('low', 'normal', 'high', 'urgent') DEFAULT 'normal',
    
    -- Processing info
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    processed_at TIMESTAMP NULL,
    processing_duration_seconds INT,
    
    -- Result
    feature_vector LONGTEXT,
    error_message TEXT,
    
    -- Batch info
    batch_id INT COMMENT 'Group processing batch',
    
    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE,
    FOREIGN KEY (individual_id) REFERENCES individuals(id) ON DELETE SET NULL,
    
    INDEX idx_status (status),
    INDEX idx_added (added_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Retraining queue';

-- ============================================================
-- TABLE: system_settings
-- Application configuration
-- ============================================================
CREATE TABLE IF NOT EXISTS system_settings (
    id INT AUTO_INCREMENT PRIMARY KEY,
    setting_key VARCHAR(100) UNIQUE NOT NULL,
    setting_value TEXT,
    setting_type ENUM('string', 'number', 'boolean', 'json') DEFAULT 'string',
    description VARCHAR(500),
    is_public BOOLEAN DEFAULT FALSE COMMENT 'Can be accessed via API without auth',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    
    INDEX idx_key (setting_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='System configuration';

-- ============================================================
-- TABLE: analytics_cache
-- Pre-computed analytics for faster dashboard loading
-- ============================================================
CREATE TABLE IF NOT EXISTS analytics_cache (
    id INT AUTO_INCREMENT PRIMARY KEY,
    
    metric VARCHAR(50)_type NOT NULL COMMENT 'e.g., daily_sightings, weekly_identifications',
    date_range_start DATE NOT NULL,
    date_range_end DATE NOT NULL,
    
    computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP,
    
    data_json JSON NOT NULL,
    
    INDEX idx_metric (metric_type, date_range_start, date_range_end)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Cached analytics data';
```

### 2.3 Initial Configuration Data

```sql
-- Insert default system settings
INSERT INTO system_settings (setting_key, setting_value, setting_type, description, is_public) VALUES
('detection.confidence_threshold', '0.4', 'number', 'YOLOX detection confidence threshold', TRUE),
('tracking.track_buffer', '300', 'number', 'BYTETracker track buffer frames', TRUE),
('tracking.match_threshold', '0.7', 'number', 'Matching threshold for tracking', TRUE),
('reid.distance_threshold', '0.6', 'number', 'Re-ID distance threshold', TRUE),
('reid.identification_threshold', '0.7', 'number', 'Identification confidence threshold', TRUE),
('gallery.max_images', '50', 'number', 'Max representative images per deer', TRUE),
('gallery.diversity_threshold', '0.7', 'number', 'Diversity threshold for representative images', TRUE),
('video.process_interval', '0.5', 'number', 'Video processing interval in seconds', TRUE),
('video.save_cropped_images', 'true', 'boolean', 'Save cropped deer images', TRUE),
('database.backup_enabled', 'false', 'boolean', 'Enable automatic database backups', FALSE),
('api.rate_limit', '100', 'number', 'API requests per minute', FALSE);
```

---

## 3. API Architecture

### 3.1 API Overview

Multiple API approaches for different use cases:

```
┌─────────────────────────────────────────────────────────────────┐
│                     API ARCHITECTURE                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────┐    ┌─────────────────┐                     │
│  │   REST API      │    │   WebSocket    │                     │
│  │   (Flask)       │    │   (Real-time)  │                     │
│  │                 │    │                 │                     │
│  │  - CRUD ops     │    │  - Live stats  │                     │
│  │  - File upload │    │  - Tracking   │                     │
│  │  - Search      │    │  - Alerts      │                     │
│  └────────┬────────┘    └────────┬────────┘                     │
│           │                      │                               │
│           └──────────┬───────────┘                               │
│                      │                                           │
│                      ▼                                           │
│           ┌─────────────────────┐                               │
│           │   FastAPI (Optional)│                              │
│           │   - Auto-docs       │                              │
│           │   - Type validation │                              │
│           └─────────────┬───────┘                               │
│                          │                                       │
│                          ▼                                       │
│           ┌─────────────────────┐                               │
│           │   Authentication    │                               │
│           │   - API Keys        │                              │
│           │   - JWT Tokens      │                              │
│           │   - OAuth2          │                              │
│           └─────────────────────┘                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 REST API Endpoints

#### Base URL: `http://localhost:5000/api/v1`

##### Individuals

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| GET | `/individuals` | List all individuals | API Key |
| GET | `/individuals/{id}` | Get individual details | API Key |
| POST | `/individuals` | Register new individual | Admin |
| PUT | `/individuals/{id}` | Update individual | Admin |
| DELETE | `/individuals/{id}` | Delete individual | Admin |
| GET | `/individuals/{id}/images` | Get individual's images | API Key |
| GET | `/individuals/{id}/sightings` | Get individual's sightings | API Key |
| GET | `/individuals/{id}/gallery` | Get feature gallery | API Key |

##### Images

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| GET | `/images` | List images (paginated) | API Key |
| GET | `/images/{id}` | Get image details | API Key |
| POST | `/images` | Upload new image | API Key |
| DELETE | `/images/{id}` | Delete image | Admin |
| GET | `/images/{id}/download` | Download original image | API Key |
| GET | `/images/{id}/thumbnail` | Get thumbnail | Public |

##### Identification

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| POST | `/identify` | Identify deer in image | API Key |
| POST | `/identify/batch` | Batch identify multiple | API Key |
| POST | `/identify/video` | Process video file | API Key |
| GET | `/identify/status/{job_id}` | Check processing status | API Key |

##### Sightings

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| GET | `/sightings` | List sightings | API Key |
| GET | `/sightings/{id}` | Get sighting details | API Key |
| POST | `/sightings` | Record new sighting | API Key |
| PUT | `/sightings/{id}/verify` | Verify/correct sighting | Admin |
| GET | `/sightings/recent` | Recent sightings | Public |

##### Videos

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| GET | `/videos` | List videos | API Key |
| GET | `/videos/{id}` | Get video details | API Key |
| POST | `/videos` | Upload video | API Key |
| DELETE | `/videos/{id}` | Delete video | Admin |
| GET | `/videos/{id}/frames` | Get extracted frames | API Key |
| GET | `/videos/{id}/output` | Get processed video | API Key |

##### Analytics

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| GET | `/analytics/dashboard` | Dashboard stats | API Key |
| GET | `/analytics/sightings` | Sighting statistics | API Key |
| GET | `/analytics/accuracy` | Model accuracy stats | Admin |
| GET | `/analytics/individuals` | Individual statistics | API Key |

##### System

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| GET | `/health` | Health check | Public |
| GET | `/settings` | Get public settings | Public |
| PUT | `/settings` | Update settings | Admin |
| GET | `/models/versions` | List model versions | API Key |
| POST | `/models/deploy` | Deploy model version | Admin |

### 3.3 API Implementation Examples

#### Flask REST API (Main)

```python
# api/app.py
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from flask_jwt_extended import JWTManager, create_access_token, jwt_required
from functools import wraps
import os
import uuid
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)
app.config['JWT_SECRET_KEY'] = os.environ.get('JWT_SECRET', 'dev-secret-key')

jwt = JWTManager(app)

# Database configuration
DB_CONFIG = {
    'host': os.environ.get('DB_HOST', 'localhost'),
    'user': os.environ.get('DB_USER', 'root'),
    'password': os.environ.get('DB_PASSWORD', ''),
    'database': os.environ.get('DB_NAME', 'deer_identification_db')
}

# ============================================================
# AUTHENTICATION
# ============================================================

def require_api_key(f):
    """Decorator for API key authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        
        # Validate API key from database
        conn = mysql.connect(**DB_CONFIG)
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE api_key = %s AND is_active = TRUE", (api_key,))
        user = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if not user:
            return jsonify({'error': 'Invalid API key'}), 401
        
        request.current_user = user
        return f(*args, **kwargs)
    return decorated_function

# ============================================================
# INDIVIDUALS
# ============================================================

@app.route('/api/v1/individuals', methods=['GET'])
@require_api_key
def get_individuals():
    """Get all individuals with pagination"""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    is_active = request.args.get('is_active', 'true').lower() == 'true'
    
    conn = mysql.connect(**DB_CONFIG)
    cursor = conn.cursor(dictionary=True)
    
    # Get total count
    cursor.execute("SELECT COUNT(*) as total FROM individuals WHERE is_active = %s", (is_active,))
    total = cursor.fetchone()['total']
    
    # Get paginated results
    offset = (page - 1) * per_page
    cursor.execute("""
        SELECT i.*, 
               (SELECT file_path FROM images WHERE individual_id = i.id AND is_representative = TRUE LIMIT 1) as representative_image
        FROM individuals i
        WHERE i.is_active = %s
        ORDER BY i.last_seen_at DESC
        LIMIT %s OFFSET %s
    """, (is_active, per_page, offset))
    
    individuals = cursor.fetchall()
    cursor.close()
    conn.close()
    
    return jsonify({
        'data': individuals,
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page
    })

@app.route('/api/v1/individuals/<int:individual_id>', methods=['GET'])
@require_api_key
def get_individual(individual_id):
    """Get individual details"""
    conn = mysql.connect(**DB_CONFIG)
    cursor = conn.cursor(dictionary=True)
    
    cursor.execute("SELECT * FROM individuals WHERE id = %s", (individual_id,))
    individual = cursor.fetchone()
    
    if not individual:
        cursor.close()
        conn.close()
        return jsonify({'error': 'Individual not found'}), 404
    
    # Get statistics
    cursor.execute("""
        SELECT COUNT(*) as sighting_count, 
               MIN(first_seen) as first_seen,
               MAX(last_seen) as last_seen
        FROM sightings WHERE individual_id = %s
    """, (individual_id,))
    stats = cursor.fetchone()
    
    cursor.close()
    conn.close()
    
    individual['stats'] = stats
    
    return jsonify(individual)

@app.route('/api/v1/individuals', methods=['POST'])
@require_api_key
def create_individual():
    """Register new individual"""
    data = request.get_json()
    
    # Validation
    required_fields = ['name']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'{field} is required'}), 400
    
    conn = mysql.connect(**DB_CONFIG)
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO individuals (name, nickname, species, sex, age_class, 
                                     first_seen_location, first_seen_lat, first_seen_lng,
                                     notes, created_by)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            data['name'],
            data.get('nickname'),
            data.get('species', 'sika_deer'),
            data.get('sex', 'unknown'),
            data.get('age_class', 'unknown'),
            data.get('location'),
            data.get('latitude'),
            data.get('longitude'),
            data.get('notes'),
            request.current_user['username']
        ))
        
        individual_id = cursor.lastrowid
        conn.commit()
        
        return jsonify({'id': individual_id, 'name': data['name']}), 201
        
    except mysql.connector.IntegrityError as e:
        conn.rollback()
        return jsonify({'error': 'Individual with this name already exists'}), 409
    finally:
        cursor.close()
        conn.close()

# ============================================================
# IDENTIFICATION
# ============================================================

@app.route('/api/v1/identify', methods=['POST'])
@require_api_key
def identify_deer():
    """Identify deer from uploaded image"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image_file = request.files['image']
    
    # Save uploaded file
    upload_dir = os.path.join(UPLOAD_FOLDER, 'temp')
    os.makedirs(upload_dir, exist_ok=True)
    
    temp_filename = f"{uuid.uuid4()}.jpg"
    temp_path = os.path.join(upload_dir, temp_filename)
    image_file.save(temp_path)
    
    try:
        # Process image with ML pipeline
        from Main.Restudy_lib import identify_individual, load_all_known_features_gallery
        
        # Load gallery
        gallery_features, gallery_labels, gallery_stats = load_all_known_features_gallery()
        
        # Load and process image
        image = Image.open(temp_path).convert('RGB')
        
        # Identify
        result = identify_individual(
            image,
            gallery_features,
            gallery_labels,
            gallery_stats,
            REID_DISTANCE_THRESHOLD=0.6
        )
        
        return jsonify({
            'result_label': result.get('result_label', 'unknown'),
            'distance': result.get('distance'),
            'confidence': 1 - result.get('distance', 1),
            'is_known': result.get('result_label') != 'unknown',
            'outliers': result.get('outliers')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ============================================================
# SIGHTINGS
# ============================================================

@app.route('/api/v1/sightings/recent', methods=['GET'])
def get_recent_sightings():
    """Get recent sightings (public endpoint)"""
    limit = request.args.get('limit', 10, type=int)
    
    conn = mysql.connect(**DB_CONFIG)
    cursor = conn.cursor(dictionary=True)
    
    cursor.execute("""
        SELECT s.*, i.name as individual_name, i.nickname
        FROM sightings s
        LEFT JOIN individuals i ON s.individual_id = i.id
        ORDER BY s.first_seen DESC
        LIMIT %s
    """, (limit,))
    
    sightings = cursor.fetchall()
    cursor.close()
    conn.close()
    
    return jsonify(sightings)

# ============================================================
# ANALYTICS
# ============================================================

@app.route('/api/v1/analytics/dashboard', methods=['GET'])
@require_api_key
def get_dashboard_analytics():
    """Get dashboard statistics"""
    conn = mysql.connect(**DB_CONFIG)
    cursor = conn.cursor(dictionary=True)
    
    # Total individuals
    cursor.execute("SELECT COUNT(*) as count FROM individuals WHERE is_active = TRUE")
    total_individuals = cursor.fetchone()['count']
    
    # Total sightings
    cursor.execute("SELECT COUNT(*) as count FROM sightings")
    total_sightings = cursor.fetchone()['count']
    
    # Today's sightings
    cursor.execute("""
        SELECT COUNT(*) as count FROM sightings 
        WHERE DATE(first_seen) = CURDATE()
    """)
    today_sightings = cursor.fetchone()['count']
    
    # This week's sightings
    cursor.execute("""
        SELECT COUNT(*) as count FROM sightings 
        WHERE YEARWEEK(first_seen) = YEARWEEK(NOW())
    """)
    week_sightings = cursor.fetchone()['count']
    
    # AI accuracy (from identification_logs)
    cursor.execute("""
        SELECT 
            COUNT(*) as total,
            SUM(CASE WHEN is_ai_correct = TRUE THEN 1 ELSE 0 END) as correct
        FROM identification_logs 
        WHERE is_ai_correct IS NOT NULL
    """)
    accuracy_data = cursor.fetchone()
    ai_accuracy = (accuracy_data['correct'] / accuracy_data['total'] * 100) if accuracy_data['total'] > 0 else 0
    
    # Recent sightings by individual
    cursor.execute("""
        SELECT i.name, COUNT(s.id) as count
        FROM individuals i
        JOIN sightings s ON i.id = s.individual_id
        WHERE s.first_seen >= DATE_SUB(NOW(), INTERVAL 7 DAY)
        GROUP BY i.id, i.name
        ORDER BY count DESC
        LIMIT 5
    """)
    top_individuals = cursor.fetchall()
    
    # Daily sightings for last 30 days
    cursor.execute("""
        SELECT DATE(first_seen) as date, COUNT(*) as count
        FROM sightings
        WHERE first_seen >= DATE_SUB(NOW(), INTERVAL 30 DAY)
        GROUP BY DATE(first_seen)
        ORDER BY date
    """)
    daily_sightings = cursor.fetchall()
    
    cursor.close()
    conn.close()
    
    return jsonify({
        'total_individuals': total_individuals,
        'total_sightings': total_sightings,
        'today_sightings': today_sightings,
        'week_sightings': week_sightings,
        'ai_accuracy': round(ai_accuracy, 2),
        'top_individuals': top_individuals,
        'daily_sightings': daily_sightings
    })

# ============================================================
# HEALTH CHECK
# ============================================================

@app.route('/api/v1/health', methods=['GET'])
def health_check():
    """Public health check endpoint"""
    status = {
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '1.0.0'
    }
    
    # Check database
    try:
        conn = mysql.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        cursor.close()
        conn.close()
        status['database'] = 'connected'
    except Exception as e:
        status['database'] = f'error: {str(e)}'
        status['status'] = 'degraded'
    
    return jsonify(status)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
```

#### FastAPI Alternative

```python
# api_fast/main.py
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.security import APIKeyHeader, HTTPBearer
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
import mysql.connector
from contextlib import asynccontextmanager

app = FastAPI(
    title="WildGuard AI API",
    description="Deer Identification & Tracking System API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Security
API_KEY_HEADER = APIKeyHeader(name="X-API-Key")

# Database connection
def get_db():
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="deer_identification_db"
    )
    return conn

# ============================================================
# Pydantic Models
# ============================================================

class IndividualBase(BaseModel):
    name: str
    nickname: Optional[str] = None
    species: str = "sika_deer"
    sex: str = "unknown"
    age_class: str = "unknown"

class IndividualCreate(IndividualBase):
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location: Optional[str] = None
    notes: Optional[str] = None

class IndividualResponse(IndividualBase):
    id: int
    sighting_count: int
    image_count: int
    is_active: bool
    created_at: datetime
    last_seen_at: Optional[datetime]
    
    class Config:
        from_attributes = True

class SightingResponse(BaseModel):
    id: int
    individual_id: int
    individual_name: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]
    confidence_score: Optional[float]
    first_seen: datetime
    
    class Config:
        from_attributes = True

class IdentificationResult(BaseModel):
    result_label: str
    distance: float
    confidence: float
    is_known: bool

class DashboardStats(BaseModel):
    total_individuals: int
    total_sightings: int
    today_sightings: int
    week_sightings: int
    ai_accuracy: float

# ============================================================
# Endpoints
# ============================================================

@app.get("/")
async def root():
    return {"message": "WildGuard AI API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

# Individuals
@app.get("/individuals", response_model=List[IndividualResponse])
async def list_individuals(skip: int = 0, limit: int = 20):
    conn = get_db()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT * FROM individuals 
        WHERE is_active = TRUE 
        ORDER BY last_seen_at DESC 
        LIMIT %s OFFSET %s
    """, (limit, skip))
    results = cursor.fetchall()
    cursor.close()
    conn.close()
    return results

@app.post("/individuals", response_model=dict)
async def create_individual(individual: IndividualCreate):
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO individuals (name, nickname, species, sex, age_class, 
                                   first_seen_location, first_seen_lat, first_seen_lng, notes)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            individual.name, individual.nickname, individual.species,
            individual.sex, individual.age_class, individual.location,
            individual.latitude, individual.longitude, individual.notes
        ))
        conn.commit()
        return {"id": cursor.lastrowid, "name": individual.name}
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        cursor.close()
        conn.close()

@app.get("/individuals/{individual_id}", response_model=IndividualResponse)
async def get_individual(individual_id: int):
    conn = get_db()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM individuals WHERE id = %s", (individual_id,))
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    
    if not result:
        raise HTTPException(status_code=404, detail="Individual not found")
    return result

# Sightings
@app.get("/sightings/recent", response_model=List[SightingResponse])
async def get_recent_sightings(limit: int = 10):
    conn = get_db()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT s.*, i.name as individual_name
        FROM sightings s
        LEFT JOIN individuals i ON s.individual_id = i.id
        ORDER BY s.first_seen DESC
        LIMIT %s
    """, (limit,))
    results = cursor.fetchall()
    cursor.close()
    conn.close()
    return results

# Analytics
@app.get("/analytics/dashboard", response_model=DashboardStats)
async def get_dashboard():
    conn = get_db()
    cursor = conn.cursor(dictionary=True)
    
    cursor.execute("SELECT COUNT(*) as count FROM individuals WHERE is_active = TRUE")
    total_individuals = cursor.fetchone()['count']
    
    cursor.execute("SELECT COUNT(*) as count FROM sightings")
    total_sightings = cursor.fetchone()['count']
    
    cursor.execute("SELECT COUNT(*) as count FROM sightings WHERE DATE(first_seen) = CURDATE()")
    today_sightings = cursor.fetchone()['count']
    
    cursor.execute("SELECT COUNT(*) as count FROM sightings WHERE YEARWEEK(first_seen) = YEARWEEK(NOW())")
    week_sightings = cursor.fetchone()['count']
    
    cursor.execute("""
        SELECT COUNT(*) as total,
               SUM(CASE WHEN is_ai_correct = TRUE THEN 1 ELSE 0 END) as correct
        FROM identification_logs WHERE is_ai_correct IS NOT NULL
    """)
    accuracy_data = cursor.fetchone()
    ai_accuracy = (accuracy_data['correct'] / accuracy_data['total'] * 100) if accuracy_data['total'] > 0 else 0
    
    cursor.close()
    conn.close()
    
    return DashboardStats(
        total_individuals=total_individuals,
        total_sightings=total_sightings,
        today_sightings=today_sightings,
        week_sightings=week_sightings,
        ai_accuracy=round(ai_accuracy, 2)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 3.4 WebSocket API (Real-time)

```python
# api/websocket.py
import asyncio
import json
from datetime import datetime
import websockets
from collections import defaultdict

class TrackingWebSocketServer:
    def __init__(self, host='0.0.0.0', port=8765):
        self.host = host
        self.port = port
        self.clients = set()
        self.active_tracking = {}  # tracking_id -> client
        
    async def register(self, websocket):
        self.clients.add(websocket)
        print(f"Client connected: {websocket.remote_address}")
        
    async def unregister(self, websocket):
        self.clients.discard(websocket)
        # Clean up any tracking sessions
        for tid in list(self.active_tracking.keys()):
            if self.active_tracking[tid] == websocket:
                del self.active_tracking[tid]
        print(f"Client disconnected: {websocket.remote_address}")
        
    async def handle_message(self, websocket, message):
        data = json.loads(message)
        msg_type = data.get('type')
        
        if msg_type == 'start_tracking':
            # Start real-time tracking session
            session_id = data.get('session_id')
            self.active_tracking[session_id] = websocket
            await websocket.send(json.dumps({
                'type': 'tracking_started',
                'session_id': session_id
            }))
            
        elif msg_type == 'stop_tracking':
            session_id = data.get('session_id')
            if session_id in self.active_tracking:
                del self.active_tracking[session_id]
                
        elif msg_type == 'get_stats':
            # Send current statistics
            await websocket.send(json.dumps({
                'type': 'stats',
                'data': {
                    'total_detections': 150,
                    'active_tracks': len(self.active_tracking),
                    'timestamp': datetime.utcnow().isoformat()
                }
            }))
    
    async def broadcast_tracking_update(self, data):
        """Broadcast tracking update to all connected clients"""
        if self.clients:
            message = json.dumps({
                'type': 'tracking_update',
                'data': data,
                'timestamp': datetime.utcnow().isoformat()
            })
            await asyncio.gather(
                *[client.send(message) for client in self.clients],
                return_exceptions=True
            )
    
    async def handler(self, websocket):
        await self.register(websocket)
        try:
            async for message in websocket:
                await self.handle_message(websocket, message)
        finally:
            await self.unregister(websocket)
    
    async def start(self):
        async with websockets.serve(self.handler, self.host, self.port):
            print(f"WebSocket server started on {self.host}:{self.port}")
            await asyncio.Future()  # Run forever

# Run server
if __name__ == "__main__":
    server = TrackingWebSocketServer()
    asyncio.run(server.start())
```

---

## 4. Integration Approaches

### 4.1 Option A: Direct Integration (XAMPP MySQL)

```
┌─────────────────────────────────────────────────────────────────┐
│                    OPTION A: DIRECT MYSQL                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   Flask/FastAPI ──────▶ XAMPP MySQL (localhost:3306)            │
│                                                                  │
│   Pros:                                                          │
│   • Simple setup                                                 │
│   • Direct database access                                       │
│   • Low latency                                                  │
│   • Full SQL capabilities                                        │
│                                                                  │
│   Cons:                                                          │
│   • Not scalable                                                 │
│   • Single point of failure                                      │
│   • Requires VPN for remote access                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 Option B: REST API Layer

```
┌─────────────────────────────────────────────────────────────────┐
│                    OPTION B: REST API LAYER                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   Clients ──────▶ REST API ──────▶ XAMPP MySQL                  │
│   (Mobile/Web)    (Flask)       (localhost)                     │
│                                                                  │
│   Pros:                                                          │
│   • Decoupled architecture                                       │
│   • Multiple clients can connect                                 │
│   • Easy to add caching                                          │
│   • Can be deployed separately                                   │
│                                                                  │
│   Cons:                                                          │
│   • Additional complexity                                         │
│   • Need to maintain API server                                  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 4.3 Option C: Cloud-Ready (Recommended)

```
┌─────────────────────────────────────────────────────────────────┐
│                 OPTION C: CLOUD-READY                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────┐    ┌──────────┐    ┌──────────────────┐        │
│   │  Mobile   │    │   Web    │    │  Desktop Client  │        │
│   │   App    │    │ Dashboard │    │                  │        │
│   └────┬─────┘    └────┬─────┘    └────────┬─────────┘        │
│        │               │                    │                  │
│        └───────────────┼────────────────────┘                  │
│                        │                                         │
│                        ▼                                         │
│               ┌─────────────────┐                                │
│               │   API Gateway  │                                │
│               │  (AWS/GCloud)  │                                │
│               └────────┬────────┘                                │
│                        │                                         │
│        ┌───────────────┼───────────────┐                         │
│        ▼               ▼               ▼                        │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐                   │
│  │  MySQL   │    │  Object  │    │  ML      │                   │
│  │  RDS     │    │  Storage │    │  Lambda  │                   │
│  └──────────┘    └──────────┘    └──────────┘                   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Mobile App Backend Integration

### 5.1 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│              MOBILE APP → BACKEND INTEGRATION                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────────┐   │
│  │   Mobile   │────▶│  REST API   │────▶│  XAMPP MySQL    │   │
│  │    App     │     │  (Flask)    │     │                 │   │
│  └─────────────┘     └──────┬──────┘     └─────────────────┘   │
│                              │                                    │
│                              ▼                                    │
│                     ┌───────────────┐                            │
│                     │  ML Pipeline  │                            │
│                     │  Processing   │                            │
│                     └───────────────┘                            │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Mobile API Client

```typescript
// Mobile App API Service

const API_BASE_URL = 'http://YOUR_LOCAL_IP:5000/api/v1';

class ApiService {
  private apiKey: string = '';
  
  setApiKey(key: string) {
    this.apiKey = key;
  }
  
  private async request<T>(
    endpoint: string,
    options: RequestInit = {}
  ): Promise<T> {
    const url = `${API_BASE_URL}${endpoint}`;
    
    const headers: HeadersInit = {
      'Content-Type': 'application/json',
      'X-API-Key': this.apiKey,
      ...options.headers,
    };
    
    const response = await fetch(url, {
      ...options,
      headers,
    });
    
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.message || 'API request failed');
    }
    
    return response.json();
  }
  
  // Individuals
  async getIndividuals(page = 1): Promise<PaginatedResponse<Individual>> {
    return this.request(`/individuals?page=${page}&per_page=20`);
  }
  
  async getIndividual(id: number): Promise<Individual> {
    return this.request(`/individuals/${id}`);
  }
  
  async createIndividual(data: CreateIndividualDto): Promise<Individual> {
    return this.request('/individuals', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }
  
  // Identification
  async identifyDeer(imageUri: string): Promise<IdentificationResult> {
    const formData = new FormData();
    formData.append('image', {
      uri: imageUri,
      type: 'image/jpeg',
      name: 'deer.jpg',
    } as any);
    
    const response = await fetch(`${API_BASE_URL}/identify`, {
      method: 'POST',
      headers: {
        'X-API-Key': this.apiKey,
      },
      body: formData,
    });
    
    return response.json();
  }
  
  // Sightings
  async getRecentSightings(limit = 10): Promise<Sighting[]> {
    return this.request(`/sightings/recent?limit=${limit}`);
  }
  
  // Analytics
  async getDashboardStats(): Promise<DashboardStats> {
    return this.request('/analytics/dashboard');
  }
}

export const api = new ApiService();
```

### 5.3 Real-time Updates with WebSocket

```typescript
// Mobile WebSocket Service for real-time tracking

class WebSocketService {
  private ws: WebSocket | null = null;
  private listeners: Map<string, Function[]> = new Map();
  
  connect(serverUrl: string) {
    this.ws = new WebSocket(serverUrl);
    
    this.ws.onopen = () => {
      console.log('WebSocket connected');
      this.emit('connected', {});
    };
    
    this.ws.onmessage = (event) => {
      const message = JSON.parse(event.data);
      this.emit(message.type, message.data);
    };
    
    this.ws.onerror = (error) => {
      console.error('WebSocket error:', error);
      this.emit('error', error);
    };
    
    this.ws.onclose = () => {
      console.log('WebSocket disconnected');
      this.emit('disconnected', {});
    };
  }
  
  on(event: string, callback: Function) {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, []);
    }
    this.listeners.get(event)!.push(callback);
  }
  
  off(event: string, callback: Function) {
    const callbacks = this.listeners.get(event);
    if (callbacks) {
      const index = callbacks.indexOf(callback);
      if (index > -1) {
        callbacks.splice(index, 1);
      }
    }
  }
  
  private emit(event: string, data: any) {
    const callbacks = this.listeners.get(event);
    if (callbacks) {
      callbacks.forEach((cb) => cb(data));
    }
  }
  
  send(type: string, data: any) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type, ...data }));
    }
  }
  
  disconnect() {
    this.ws?.close();
    this.ws = null;
  }
}

export const wsService = new WebSocketService();
```

---

## 6. Web Dashboard API

### 6.1 Dashboard Integration

```javascript
// web/dashboard-api.js

const API_BASE = 'http://localhost:5000/api/v1';

class DashboardAPI {
  constructor(apiKey) {
    this.apiKey = apiKey;
  }
  
  get headers() {
    return {
      'X-API-Key': this.apiKey,
      'Content-Type': 'application/json',
    };
  }
  
  async fetchJson(url, options = {}) {
    const response = await fetch(url, {
      ...options,
      headers: { ...this.headers, ...options.headers },
    });
    return response.json();
  }
  
  // Get all data needed for dashboard
  async getDashboardData() {
    const [stats, recentSightings, topIndividuals, dailyData] = await Promise.all([
      this.fetchJson(`${API_BASE}/analytics/dashboard`),
      this.fetchJson(`${API_BASE}/sightings/recent?limit=20`),
      this.fetchJson(`${API_BASE}/individuals?per_page=10`),
      this.fetchJson(`${API_BASE}/analytics/daily?days=30`),
    ]);
    
    return {
      stats,
      recentSightings,
      topIndividuals,
      dailyData,
    };
  }
  
  // Subscribe to real-time updates
  subscribeToTracking(callback) {
    const ws = new WebSocket('ws://localhost:8765');
    
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === 'tracking_update') {
        callback(data.data);
      }
    };
    
    return () => ws.close();
  }
}

// Usage
const dashboard = new DashboardAPI('your-api-key');

// Load dashboard
async function loadDashboard() {
  const data = await dashboard.getDashboardData();
  
  // Update UI
  document.getElementById('total-individuals').textContent = data.stats.total_individuals;
  document.getElementById('today-sightings').textContent = data.stats.today_sightings;
  document.getElementById('ai-accuracy').textContent = `${data.stats.ai_accuracy}%`;
  
  // Render charts
  renderSightingsChart(data.dailyData);
  renderTopIndividuals(data.topIndividuals);
}

// Subscribe to real-time updates
const unsubscribe = dashboard.subscribeToTracking((trackingData) => {
  updateLiveTrackingUI(trackingData);
});
```

---

## 7. Cloud Deployment Options

### 7.1 AWS Deployment

```yaml
# aws/cloudformation-template.yaml
AWSTemplateFormatVersion: '2010-09-09'
Description: 'WildGuard AI Deployment'

Resources:
  # RDS MySQL Instance
  WildGuardDB:
    Type: AWS::RDS::DBInstance
    Properties:
      DBInstanceIdentifier: wildguard-mysql
      Engine: mysql
      EngineVersion: '8.0'
      DBInstanceClass: db.t3.micro
      AllocatedStorage: 20
      MasterUsername: admin
      MasterUserPassword: '{{resolve:secretsmanager:wildguard-db-password}}'
      
  # S3 Bucket for Images
  ImageBucket:
    Type: AWS::S3::Bucket
    Properties:
      BucketName: wildguard-images
      CorsConfiguration:
        CorsRules:
          - AllowedHeaders: ['*']
            AllowedMethods: [GET, PUT, POST]
            AllowedOrigins: ['*']
            
  # ECS Task Definition for API
  APITaskDefinition:
    Type: AWS::ECS::TaskDefinition
    Properties:
      Family: wildguard-api
      NetworkMode: awsvpc
      ContainerDefinitions:
        - Name: wildguard-api
          Image: wildguard/api:latest
          Environment:
            - Name: DB_HOST
              Value: !GetAtt WildGuardDB.Endpoint.Address
            - Name: DB_NAME
              Value: deer_identification_db
          PortMappings:
            - ContainerPort: 5000
              
  # API Gateway
  APIGateway:
    Type: AWS::ApiGateway::RestApi
    Properties:
      Name: WildGuard API
      Description: Deer Identification API
```

### 7.2 Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Environment variables
ENV FLASK_APP=api/app.py
ENV PYTHONUNBUFFERED=1

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "4", "api:app"]
```

```yaml
# docker-compose.yml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "5000:5000"
    environment:
      - DB_HOST=mysql
      - DB_USER=root
      - DB_PASSWORD=password
      - DB_NAME=deer_identification_db
    depends_on:
      - mysql
    volumes:
      - ./uploads:/app/uploads
      
  mysql:
    image: mysql:8.0
    environment:
      MYSQL_ROOT_PASSWORD: password
      MYSQL_DATABASE: deer_identification_db
    volumes:
      - mysql_data:/var/lib/mysql
      - ./init.sql:/docker-entrypoint-initdb.d/init.sql
    ports:
      - "3306:3306"
      
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
    depends_on:
      - api

volumes:
  mysql_data:
```

---

## 8. Security Implementation

### 8.1 API Key Management

```python
# Generate secure API keys
import secrets
import hashlib
from datetime import datetime, timedelta

def generate_api_key():
    """Generate a secure random API key"""
    return secrets.token_urlsafe(32)

def hash_api_key(api_key: str) -> str:
    """Hash API key for storage"""
    return hashlib.sha256(api_key.encode()).hexdigest()

def create_user_with_api_key(username: str, email: str, password: str, role: str = 'viewer'):
    """Create user and generate API key"""
    api_key = generate_api_key()
    api_key_hash = hash_api_key(api_key)
    
    # Store in database
    cursor.execute("""
        INSERT INTO users (username, email, password_hash, api_key, role)
        VALUES (%s, %s, %s, %s, %s)
    """, (username, email, hash_password(password), api_key_hash, role))
    
    return api_key  # Return plain key to user (only once!)
```

### 8.2 Rate Limiting

```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(
    app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# Apply to specific endpoints
@app.route('/identify', methods=['POST'])
@limiter.limit("10 per minute")
@require_api_key
def identify_deer():
    # ...
```

---

## 9. Implementation Roadmap

### Phase 1: Database Setup (Week 1)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 1.1 | Setup XAMPP MySQL | Running MySQL instance |
| 1.2 | Create database schema | All tables created |
| 1.3 | Insert initial data | Default settings |
| 1.4 | Test connections | Working DB connection |

### Phase 2: REST API (Week 2-3)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 2.1 | Setup Flask project | Project structure |
| 2.2 | Implement auth | API key system |
| 2.3 | CRUD endpoints | Individuals, Images |
| 2.4 | ML integration | Identification endpoint |
| 2.5 | Analytics | Dashboard stats |

### Phase 3: WebSocket (Week 4)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 3.1 | WebSocket server | Running WS server |
| 3.2 | Real-time tracking | Live updates |
| 3.3 | Client integration | Dashboard WS |

### Phase 4: Integration (Week 5-6)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 4.1 | Mobile app API | API client library |
| 4.2 | Web dashboard | Full integration |
| 4.3 | Testing | API tests |

### Phase 5: Deployment (Week 7-8)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 5.1 | Docker setup | Container images |
| 5.2 | Cloud deployment | AWS/GCloud setup |
| 5.3 | Documentation | Full API docs |

---

## Appendix A: Quick Start

### Start XAMPP MySQL

```bash
# Via XAMPP Control Panel
# 1. Start Apache
# 2. Start MySQL
```

### Initialize Database

```bash
mysql -u root -p < schema.sql
```

### Run API Server

```bash
cd api
pip install -r requirements.txt
python app.py
```

### Test API

```bash
# Get API key (via database or admin panel)
export API_KEY="your-api-key"

# Test endpoints
curl -H "X-API-Key: $API_KEY" http://localhost:5000/api/v1/health
curl -H "X-API-Key: $API_KEY" http://localhost:5000/api/v1/individuals
curl -H "X-API-Key: $API_KEY" http://localhost:5000/api/v1/analytics/dashboard
```

---

## Appendix B: API Response Formats

### Success Response

```json
{
  "success": true,
  "data": { ... },
  "message": "Operation completed"
}
```

### Error Response

```json
{
  "success": false,
  "error": "Error message",
  "code": "ERROR_CODE"
}
```

### Paginated Response

```json
{
  "data": [ ... ],
  "total": 100,
  "page": 1,
  "per_page": 20,
  "total_pages": 5
}
```

---

**Document Version:** 1.0  
**Created:** March 2026  
**Author:** WildGuard AI Development Team
