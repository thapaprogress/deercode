# DeerWatch Mobile App - Two-Phase Implementation Plan

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Technology Stack Recommendations](#2-technology-stack-recommendations)
3. [Phase 1: Mobile App (Field Data Collection)](#3-phase-1-mobile-app-field-data-collection)
4. [Phase 2: Backend Integration](#4-phase-2-backend-integration)
5. [System Architecture](#5-system-architecture)
6. [Data Flow](#6-data-flow)
7. [Implementation Details](#7-implementation-details)
8. [Security Considerations](#8-security-considerations)
9. [Cost Estimation](#9-cost-estimation)
10. [Timeline](#10-timeline)

---

## 1. Project Overview

### Objective
Build a mobile application for field researchers to capture deer images with GPS coordinates, automatically sync to Firebase, and have the existing ML system identify whether the deer is a new or known individual.

### Key Requirements
1. **Simple & Fast UI**: Minimal clicks to capture and submit
2. **GPS Coordinates**: Automatic location capture with each image
3. **Offline Support**: Work in areas with poor connectivity
4. **Firebase Integration**: Real-time sync with cloud database
5. **ML Pipeline Integration**: Automated identification workflow
6. **React Native**: Cross-platform (iOS/Android) from single codebase

---

## 2. Technology Stack Recommendations

### Mobile App (React Native + Expo)
| Component | Technology | Version | Justification |
|-----------|------------|---------|---------------|
| Framework | React Native (Expo) | SDK 52+ | Faster development, easier builds |
| Language | TypeScript | 5.x | Type safety, better IDE support |
| Camera | expo-camera | Latest | Native camera access |
| Location | expo-location | Latest | GPS coordinates |
| Image Picker | expo-image-picker | Latest | Gallery access |
| Navigation | expo-router | Latest | File-based routing |
| State | Zustand | 5.x | Lightweight, TypeScript-friendly |
| Storage | @react-native-async-storage/async-storage | Latest | Local persistence |

### Backend Services (Firebase)
| Service | Technology | Use Case |
|---------|------------|----------|
| Database | Cloud Firestore | Primary database (recommended over Realtime DB) |
| Storage | Firebase Cloud Storage | Image file storage |
| Auth | Firebase Authentication | Admin/user access |
| Functions | Firebase Cloud Functions | ML pipeline triggers |
| Hosting | Firebase Hosting | Web dashboard (optional) |

### Why Firestore over Realtime Database?
- **Query Support**: Firestore allows complex queries (e.g., "all deer from this location range")
- **Scalability**: Better scaling for growing datasets
- **Offline Support**: Native offline data syncing
- **Official Recommendation**: Google recommends Firestore for new projects

---

## 3. Phase 1: Mobile App (Field Data Collection)

### 3.1 App Screens

```
┌─────────────────────────────────────────────────────────────┐
│                        APP STRUCTURE                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐             │
│  │  Home    │───▶│ Capture  │───▶│ Preview  │             │
│  │  Screen  │    │  Screen  │    │  Screen  │             │
│  └──────────┘    └──────────┘    └──────────┘             │
│       │                                     │               │
│       │                                     ▼               │
│       │                              ┌──────────┐           │
│       │                              │ Success  │           │
│       │                              │  Screen  │           │
│       │                              └──────────┘           │
│       │                                     │               │
│       ▼                                     │               │
│  ┌──────────┐                              │               │
│  │ History  │◀─────────────────────────────┘               │
│  │  Screen  │                                                │
│  └──────────┘                                                │
│       │                                                      │
│       ▼                                                      │
│  ┌──────────┐                                                │
│  │ Settings │                                                │
│  │  Screen  │                                                │
│  └──────────┘                                                │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 Screen Details

#### Screen 1: Home Screen
- Quick stats (uploads today, pending sync)
- Large "Capture" button (primary action)
- Recent captures preview
- Navigation to History/Settings

#### Screen 2: Capture Screen
- Live camera preview
- Capture button (center bottom)
- Flash toggle
- Camera flip (front/back)
- GPS status indicator (shows coordinates)

#### Screen 3: Preview Screen
- Captured image preview
- Auto-filled GPS coordinates (editable)
- Auto-filled timestamp (editable)
- Notes text input (optional)
- Species selector (deer/other)
- "Submit" button

#### Screen 4: Success Screen
- Confirmation message
- Quick action: "Capture Another"
- Show identification result (if processed)

#### Screen 5: History Screen
- List of all captured images
- Filter by: All, Identified, Pending, New
- Search by date/location
- Tap to view details

#### Screen 6: Settings Screen
- User profile
- Sync settings (WiFi only option)
- Server URL configuration
- Clear cache
- About/Version info

### 3.3 Key Features

#### GPS & Location
```typescript
// Using expo-location
import * as Location from 'expo-location';

async function getLocation(): Promise<Location.LocationObject> {
  const { status } = await Location.requestForegroundPermissionsAsync();
  if (status !== 'granted') {
    throw new Error('Location permission denied');
  }
  
  const location = await Location.getCurrentPositionAsync({
    accuracy: Location.Accuracy.High,
  });
  
  return location;
}

// Result includes:
// - coords.latitude
// - coords.longitude  
// - coords.altitude
// - coords.accuracy
// - timestamp
```

#### Image Capture with Metadata
```typescript
// Capture image with camera
const takePhoto = async (): Promise<CapturedImage> => {
  const location = await getLocation();
  
  const photo = await cameraRef.current.takePictureAsync({
    quality: 0.8,
    base64: false,
    exif: true,
  });
  
  return {
    uri: photo.uri,
    latitude: location.coords.latitude,
    longitude: location.coords.longitude,
    altitude: location.coords.altitude,
    accuracy: location.coords.accuracy,
    timestamp: location.timestamp,
    deviceInfo: Device.modelName,
  };
};
```

#### Offline-First Architecture
```typescript
// Store locally first, sync when online
import AsyncStorage from '@react-native-async-storage/async-storage';

class OfflineStorage {
  private pendingUploads: string = '@pending_uploads';
  
  async saveLocally(imageData: ImageData): Promise<string> {
    const id = uuidv4();
    const record = {
      id,
      ...imageData,
      status: 'pending',
      createdAt: new Date().toISOString(),
    };
    
    const existing = await this.getPending();
    existing.push(record);
    await AsyncStorage.setItem(this.pendingUploads, JSON.stringify(existing));
    
    return id;
  }
  
  async syncWhenOnline(): Promise<void> {
    const netInfo = await NetInfo.fetch();
    if (netInfo.isConnected) {
      // Upload all pending
      const pending = await this.getPending();
      for (const record of pending) {
        await this.uploadToFirebase(record);
      }
    }
  }
}
```

---

## 4. Phase 2: Backend Integration

### 4.1 Firebase Cloud Functions

```
┌─────────────────────────────────────────────────────────────────┐
│                    BACKEND PROCESSING FLOW                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Mobile    │────▶│  Firestore        │────▶│ Cloud Functions │
│   App       │     │  Trigger          │     │  (onCreate)     │
└─────────────┘     └──────────────────┘     └─────────────────┘
                                                        │
                                                        ▼
                                              ┌─────────────────┐
                                              │  Image Upload   │
                                              │  to Storage     │
                                              └─────────────────┘
                                                        │
                                                        ▼
                                              ┌─────────────────┐
                                              │  ML Pipeline    │
                                              │  (Identification)│
                                              └─────────────────┘
                                                        │
                              ┌───────────────────────────┤
                              │                           │
                              ▼                           ▼
                    ┌─────────────────┐     ┌─────────────────┐
                    │  Deer is KNOWN  │     │  Deer is NEW    │
                    │  - Update DB    │     │  - Create new   │
                    │  - Notify user  │     │  - Queue for    │
                    │                 │     │    retraining   │
                    └─────────────────┘     └─────────────────┘
                                                      │
                                                      ▼
                                            ┌─────────────────┐
                                            │  Retraining     │
                                            │  Pipeline       │
                                            └─────────────────┘
```

### 4.2 Cloud Function Implementation

```typescript
// functions/src/index.ts
import * as functions from 'firebase-functions';
import * as admin from 'firebase-admin';
import { spawn } from 'child-process-promise';
import * as path from 'path';

admin.initializeApp();

const db = admin.firestore();
const storage = admin.storage();

// Trigger: When new image uploaded to Firestore
export const processDeerImage = functions.firestore
  .document('captures/{captureId}')
  .onCreate(async (snap, context) => {
    const captureData = snap.data();
    const captureId = context.params.captureId;
    
    // 1. Update status to "processing"
    await snap.ref.update({ status: 'processing' });
    
    try {
      // 2. Get image from storage
      const imageUrl = await getDownloadURL(captureData.imagePath);
      
      // 3. Call ML identification API (your existing system)
      const identificationResult = await identifyDeer(imageUrl);
      
      // 4. Handle result
      if (identificationResult.isKnown) {
        // Update with known deer info
        await snap.ref.update({
          status: 'identified',
          deerId: identificationResult.deerId,
          deerName: identificationResult.deerName,
          confidence: identificationResult.confidence,
          identifiedAt: admin.firestore.FieldValue.serverTimestamp(),
        });
        
        // Send notification to app
        await sendNotification(captureData.userId, {
          title: 'Deer Identified!',
          body: `This is ${identificationResult.deerName}`,
        });
      } else {
        // New deer - queue for retraining
        await snap.ref.update({
          status: 'new_deer_pending',
          isNewDeer: true,
          needsRetraining: true,
        });
        
        // Add to retraining queue
        await db.collection('retraining_queue').add({
          captureId,
          imagePath: captureData.imagePath,
          addedAt: admin.firestore.FieldValue.serverTimestamp(),
          status: 'pending',
        });
      }
      
    } catch (error) {
      console.error('Processing error:', error);
      await snap.ref.update({
        status: 'error',
        errorMessage: error.message,
      });
    }
  });

// Function to trigger retraining
export const triggerRetraining = functions.pubsub
  .schedule('every 60 minutes')
  .onRun(async (context) => {
    const queue = await db.collection('retraining_queue')
      .where('status', '==', 'pending')
      .limit(10)
      .get();
    
    if (queue.empty) {
      console.log('No items in retraining queue');
      return;
    }
    
    // Call your existing retraining script
    await spawn('python', [
      '/workspace/retraining/retrain_main.py',
      '--auto',
    ]);
    
    // Update queue status
    const batch = db.batch();
    queue.forEach(doc => {
      batch.update(doc.ref, { 
        status: 'processing',
        processedAt: admin.firestore.FieldValue.serverTimestamp(),
      });
    });
    await batch.commit();
  });
```

### 4.3 ML API Server

```python
# API server to wrap existing ML system
from flask import Flask, request, jsonify
import subprocess
import os

app = Flask(__name__)

@app.route('/identify', methods=['POST'])
def identify_deer():
    """
    Identify deer from image URL
    """
    data = request.get_json()
    image_url = data.get('image_url')
    
    if not image_url:
        return jsonify({'error': 'image_url required'}), 400
    
    # Download image from URL to temp
    # Run identification using existing system
    result = subprocess.run([
        'python', 'Main/identify_single.py',
        '--image', image_url
    ], capture_output=True, text=True)
    
    if result.returncode == 0:
        return jsonify({
            'isKnown': True,
            'deerId': result.deer_id,
            'deerName': result.deer_name,
            'confidence': result.confidence
        })
    else:
        return jsonify({
            'isKnown': False,
            'confidence': 0.0
        })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
```

---

## 5. System Architecture

### 5.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          COMPLETE SYSTEM ARCHITECTURE                         │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                              MOBILE APP (React Native)                       │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐        │
│  │   UI    │  │  State  │  │  Cache  │  │  GPS    │  │ Camera  │        │
│  │ Screens │  │ (Zustand)│  │ (Local) │  │ Service │  │ Service │        │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘        │
│       │            │            │            │            │                │
│       └────────────┴────────────┴────────────┴────────────┘                │
│                                    │                                        │
└────────────────────────────────────┼────────────────────────────────────────┘
                                     │ HTTPS
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FIREBASE CLOUD                                  │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐           │
│  │  Cloud Firestore │  │ Cloud Storage   │  │Cloud Functions  │           │
│  │                  │  │                 │  │                 │           │
│  │ - captures/      │  │ /images/        │  │ - processImage  │           │
│  │ - deer/          │  │   {uuid}.jpg    │  │ - triggerML     │           │
│  │ - users/         │  │                 │  │ - retrainQueue  │           │
│  │ - retrain_queue │  │                 │  │                 │           │
│  └────────┬─────────┘  └────────┬────────┘  └────────┬────────┘           │
│           │                     │                     │                     │
│           │                     │                     │                     │
└───────────┼─────────────────────┼─────────────────────┼─────────────────────┘
            │                     │                     │
            │                     │         ┌───────────┴───────────┐
            │                     │         │                       │
            ▼                     ▼         ▼                       ▼
    ┌──────────────┐     ┌──────────────┐    ┌──────────────┐  ┌──────────────┐
    │  ML API      │     │  Existing     │    │  Retraining  │  │  Admin       │
    │  Server      │     │  ML System   │    │  Pipeline    │  │  Dashboard   │
    │  (Python/    │────▶│  (SimpleCNN) │◀───│  (EWC/       │  │  (Web)       │
    │   Flask)     │     │  YOLOX       │    │   Distill)   │  │              │
    └──────────────┘     └──────────────┘    └──────────────┘  └──────────────┘
```

### 5.2 Database Schema (Firestore)

```javascript
// Collection: users
{
  id: "user_123",
  email: "researcher@university.edu",
  displayName: "Dr. Jane Smith",
  role: "researcher", // admin, researcher, field_worker
  createdAt: Timestamp,
  lastActive: Timestamp,
}

// Collection: captures
{
  id: "capture_abc123",
  userId: "user_123",
  imagePath: "images/captures/2024/01/capture_abc123.jpg",
  thumbnailPath: "images/thumbnails/capture_abc123_thumb.jpg",
  
  // Location
  latitude: 35.6762,
  longitude: 139.6503,
  altitude: 45.2,
  accuracy: 10.0,
  locationName: "Yoyogi Park, Tokyo",
  
  // Time
  capturedAt: Timestamp,
  uploadedAt: Timestamp,
  
  // Identification Result
  status: "identified" | "processing" | "pending" | "new_deer_pending" | "error",
  isNewDeer: false,
  deerId: "deer_005",
  deerName: "deer5",
  confidence: 0.92,
  identifiedAt: Timestamp,
  
  // Metadata
  deviceModel: "iPhone 15 Pro",
  appVersion: "1.0.0",
  notes: "Spotted near entrance",
}

// Collection: deer (mirrors MySQL for quick lookups)
{
  id: "deer_005",
  name: "deer5",
  firstSeenAt: Timestamp,
  lastSeenAt: Timestamp,
  sightingCount: 45,
  typicalLocation: {
    latitude: 35.6762,
    longitude: 139.6503,
    locationName: "Yoyogi Park"
  },
  representativeImagePath: "images/deer/deer5/representative_001.jpg",
  isRetrainingPending: false,
}

// Collection: retraining_queue
{
  id: "retrain_xyz789",
  captureId: "capture_abc123",
  imagePath: "images/captures/2024/01/capture_abc123.jpg",
  status: "pending" | "processing" | "completed" | "failed",
  addedAt: Timestamp,
  processedAt: Timestamp,
  errorMessage: null,
}
```

---

## 6. Data Flow

### 6.1 Complete Data Flow

```
                    ┌─────────────────────────────────────────────────────────┐
                    │                      STEP 1                            │
                    │              User Captures Deer Image                   │
                    │   - Opens app → Capture Screen                         │
                    │   - Takes photo (auto-GPS attached)                    │
                    │   - Adds optional notes                                 │
                    │   - Taps Submit                                        │
                    └─────────────────────────────────────────────────────────┘
                                             │
                                             ▼
                    ┌─────────────────────────────────────────────────────────┐
                    │                      STEP 2                             │
                    │              Local Storage & Sync                       │
                    │   - Save to AsyncStorage (offline first)               │
                    │   - If online: Upload to Firebase Storage              │
                    │   - Create Firestore document (status: "pending")       │
                    │   - Show success to user                               │
                    └─────────────────────────────────────────────────────────┘
                                             │
                                             ▼
                    ┌─────────────────────────────────────────────────────────┐
                    │                      STEP 3                            │
                    │            Cloud Function Trigger                       │
                    │   - Firestore onCreate trigger fires                   │
                    │   - Update status to "processing"                     │
                    │   - Download image from Storage                       │
                    │   - Call ML API for identification                     │
                    └─────────────────────────────────────────────────────────┘
                                             │
                                             ▼
                    ┌─────────────────────────────────────────────────────────┐
                    │                      STEP 4                            │
                    │              ML Identification                          │
                    │   - Load image                                        │
                    │   - Extract features (SimpleCNN)                      │
                    │   - Compare with gallery (mean+std)                    │
                    │   - Return: known (deer_id) OR unknown                 │
                    └─────────────────────────────────────────────────────────┘
                                             │
                         ┌────────────────────┴────────────────────┐
                         │                                         │
                         ▼                                         ▼
    ┌────────────────────────────────────┐    ┌────────────────────────────────────┐
    │         KNOWN DEER                 │    │         NEW DEER                   │
    │  - Update capture: status="identified"│   │  - Update: status="new_deer_pending" │
    │  - Update deer: sightingCount++   │    │  - Add to retraining_queue          │
    │  - Send push notification          │    │  - Notify admin                     │
    │  - Show result in app             │    │  - Show "New deer detected!"         │
    └────────────────────────────────────┘    └────────────────────────────────────┘
                                                          │
                                                          ▼
                                            ┌────────────────────────────────────┐
                                            │         RETRAINING PIPELINE        │
                                            │  - Batch collect new images         │
                                            │  - Run retrain_main.py             │
                                            │  - Update model_final.pth          │
                                            │  - Update gallery                  │
                                            │  - Mark queue items complete        │
                                            └────────────────────────────────────┘
```

---

## 7. Implementation Details

### 7.1 Mobile App Structure

```
DeerWatch/
├── app/                        # Expo Router (file-based routing)
│   ├── (tabs)/                 # Tab navigator
│   │   ├── _layout.tsx         # Tab layout
│   │   ├── index.tsx           # Home screen
│   │   ├── history.tsx         # History screen
│   │   └── settings.tsx        # Settings screen
│   ├── capture.tsx             # Camera capture
│   ├── preview.tsx             # Preview & submit
│   └── success.tsx             # Success confirmation
├── src/
│   ├── components/             # Reusable components
│   │   ├── CaptureButton.tsx
│   │   ├── GpsIndicator.tsx
│   │   ├── ImageThumbnail.tsx
│   │   └── StatusBadge.tsx
│   ├── services/               # Business logic
│   │   ├── firebase.ts         # Firebase config & methods
│   │   ├── storage.ts          # Local storage
│   │   ├── location.ts         # GPS service
│   │   ├── camera.ts           # Camera service
│   │   └── identification.ts   # API calls
│   ├── stores/                 # Zustand stores
│   │   ├── useCaptureStore.ts
│   │   └── useAuthStore.ts
│   ├── types/                  # TypeScript types
│   │   └── index.ts
│   └── utils/                 # Utility functions
│       ├── constants.ts
│       └── helpers.ts
├── assets/                     # Images, fonts
├── App.tsx                     # Root component
├── app.json                    # Expo config
└── package.json
```

### 7.2 Key Dependencies

```json
{
  "dependencies": {
    "expo": "~52.0.0",
    "expo-camera": "~16.0.0",
    "expo-location": "~18.0.0",
    "expo-image-picker": "~16.0.0",
    "expo-router": "~4.0.0",
    "expo-notifications": "~0.29.0",
    "expo-device": "~7.0.0",
    "react-native-safe-area-context": "4.12.0",
    "zustand": "^5.0.0",
    "@react-native-async-storage/async-storage": "2.1.0",
    "firebase": "^11.0.0",
    "react-native-get-random-values": "^1.11.0",
    "uuid": "^11.0.0"
  },
  "devDependencies": {
    "typescript": "^5.0.0",
    "@types/uuid": "^10.0.0"
  }
}
```

### 7.3 Firebase Configuration

```typescript
// src/services/firebase.ts
import { initializeApp, getApps } from 'firebase/app';
import { 
  getFirestore, 
  collection, 
  addDoc, 
  doc, 
  updateDoc,
  getDoc,
  query,
  where,
  orderBy,
  limit,
  onSnapshot
} from 'firebase/firestore';
import { 
  getStorage, 
  ref, 
  uploadBytes, 
  getDownloadURL 
} from 'firebase/storage';
import { 
  getAuth, 
  signInAnonymously 
} from 'firebase/auth';
import { getMessaging, getToken, onMessage } from 'firebase/messaging';

const firebaseConfig = {
  apiKey: "YOUR_API_KEY",
  authDomain: "your-project.firebaseapp.com",
  projectId: "your-project",
  storageBucket: "your-project.appspot.com",
  messagingSenderId: "123456789",
  appId: "1:123456789:web:abc123"
};

// Initialize Firebase (singleton)
const app = getApps().length === 0 ? initializeApp(firebaseConfig) : getApps()[0];

export const db = getFirestore(app);
export const storage = getStorage(app);
export const auth = getAuth(app);

// Export services
export const capturesRef = collection(db, 'captures');
export const deerRef = collection(db, 'deer');
export const retrainingQueueRef = collection(db, 'retraining_queue');

// Helper functions
export async function uploadImage(uri: string, path: string): Promise<string> {
  const response = await fetch(uri);
  const blob = await response.blob();
  const storageRef = ref(storage, path);
  await uploadBytes(storageRef, blob);
  return getDownloadURL(storageRef);
}

export async function addCapture(captureData: CaptureData): Promise<string> {
  const docRef = await addDoc(capturesRef, captureData);
  return docRef.id;
}

export async function updateCaptureStatus(
  captureId: string, 
  status: string, 
  data: Record<string, any>
): Promise<void> {
  const docRef = doc(db, 'captures', captureId);
  await updateDoc(docRef, { status, ...data });
}
```

---

## 8. Security Considerations

### 8.1 Security Rules

```javascript
// firestore.rules
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    
    // Users can only read/write their own data
    match /users/{userId} {
      allow read, write: if request.auth != null && request.auth.uid == userId;
    }
    
    // Anyone with valid auth can create captures
    match /captures/{captureId} {
      allow create: if request.auth != null;
      allow read: if request.auth != null;
      allow update: if request.auth != null && 
        resource.data.userId == request.auth.uid ||
        request.resource.data.status == 'identified';
    }
    
    // Deer data is public read, admin write
    match /deer/{deerId} {
      allow read: if true;
      allow write: if request.auth != null && 
        get(/databases/$(database)/documents/users/$(request.auth.uid)).data.role == 'admin';
    }
    
    // Retraining queue - admin only
    match /retraining_queue/{queueId} {
      allow read, write: if request.auth != null && 
        get(/databases/$(database)/documents/users/$(request.auth.uid)).data.role == 'admin';
    }
  }
}
```

### 8.2 Storage Rules

```javascript
// storage.rules
rules_version = '2';
service firebase.storage {
  match /b/{bucket}/o {
    // Users can only upload to their own folder
    match /captures/{userId}/{fileName} {
      allow write: if request.auth != null && request.auth.uid == userId
        && request.resource.size < 10 * 1024 * 1024  // Max 10MB
        && request.resource.contentType.matches('image/.*');
      allow read: if request.auth != null;
    }
    
    // Deer images - public read
    match /deer/{deerId}/{fileName} {
      allow read: if true;
      allow write: if request.auth != null;
    }
  }
}
```

---

## 9. Cost Estimation

### 9.1 Firebase Pricing (Monthly - Estimates)

| Service | Free Tier | Paid Tier (Estimated) |
|---------|-----------|----------------------|
| Firestore | 50K reads/day | $0.10/100K reads |
| Storage | 5GB | $0.026/GB |
| Cloud Functions | 2M invocations | $0.40/1M invocations |
| Hosting | 1GB | $0.15/GB |
| Auth | Included | Included |
| Cloud Functions (Compute) | 400K GB-seconds | $0.0000125/GB-sec |

### 9.2 Estimated Monthly Cost (1000 captures/day)

| Item | Calculation | Cost |
|------|-------------|------|
| Firestore Reads | 1K × 5 reads/capture | ~$0.15 |
| Firestore Writes | 1K × 2 writes/capture | ~$0.06 |
| Storage (1GB) | 1GB × 1000 images | ~$0.026 |
| Cloud Functions | 1K × 3 functions/capture | ~$0.12 |
| **Total** | | **~$0.35/month** |

---

## 10. Timeline

### Phase 1: Mobile App (Weeks 1-4)

| Week | Tasks | Deliverables |
|------|-------|--------------|
| 1 | Setup project, Firebase, basic UI | Expo project, Firebase config |
| 2 | Camera, location, image picker | Working capture flow |
| 3 | Firebase integration, offline support | Upload functionality |
| 4 | History, settings, polish | Beta release |

### Phase 2: Backend (Weeks 5-8)

| Week | Tasks | Deliverables |
|------|-------|--------------|
| 5 | Cloud Functions setup | Basic triggers |
| 6 | ML API server | Identification endpoint |
| 7 | Retraining integration | Auto-retrain pipeline |
| 8 | Testing, bug fixes | Production release |

### Phase 3: Polish (Weeks 9-10)

| Week | Tasks | Deliverables |
|------|-------|--------------|
| 9 | Push notifications, user feedback | Enhanced UX |
| 10 | Documentation, deployment | Full release |

---

## Appendix A: Quick Start Commands

### Create Expo Project
```bash
npx create-expo-app DeerWatch --template blank-typescript
cd DeerWatch
npx expo install expo-camera expo-location expo-image-picker firebase
```

### Setup Firebase
```bash
# Install Firebase CLI
npm install -g firebase-tools
firebase login
firebase init functions
firebase init firestore
```

### Build for Testing
```bash
# iOS Simulator
npx expo run:ios

# Android
npx expo run:android

# Build APK
npx expo build:android --variant release
```

---

## Appendix B: API Reference

### Capture Object Schema
```typescript
interface Capture {
  id: string;
  userId: string;
  imagePath: string;
  thumbnailPath?: string;
  
  // Location
  latitude: number;
  longitude: number;
  altitude?: number;
  accuracy?: number;
  locationName?: string;
  
  // Time
  capturedAt: Date;
  uploadedAt: Date;
  
  // Status
  status: 'pending' | 'processing' | 'identified' | 'new_deer_pending' | 'error';
  isNewDeer: boolean;
  
  // Result
  deerId?: string;
  deerName?: string;
  confidence?: number;
  
  // Metadata
  deviceModel: string;
  appVersion: string;
  notes?: string;
}
```

---

## Appendix C: Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| Location permission denied | Show clear message, link to settings |
| Offline upload fails | Queue locally, retry on connection |
| ML processing timeout | Increase function timeout in firebase.json |
| Image too large | Compress before upload (quality: 0.7) |

---

*Document Version: 1.0*
*Created: 2024*
*Project: DeerWatch Mobile Integration*
