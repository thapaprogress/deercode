import cv2
import numpy as np
from ultralytics import YOLO
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracker.byte_tracker import STrack

import time

class Args:
    def __init__(self):
        self.track_thresh = 0.3
        self.track_buffer = 150 #一度見失った個体を、トラッカーが何フレーム（何秒間）記憶しておくか 30=1s
        self.match_thresh = 0.6
        self.mot20 = False

# 動画入力（ファイル or カメラ）
video_path = r"/app/Test_Data/test_videos/deer_sample_video_2.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: 動画ファイルが開けません")
    exit()

# 動画のサイズとFPSを取得
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30.0  # フォールバック値

ret, first_frame = cap.read()
if not ret:
    print("Error: 最初のフレームを読み込めません")
    cap.release()
    exit()

height, width = first_frame.shape[:2]

# 出力設定
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_tracked.mp4', fourcc, fps, (width, height))

# YOLOv8ロード（自分で学習させたモデル）
model = YOLO(r'/app/PartCropper/weights.pt')

# ByteTrack初期化
args = Args()
tracker = BYTETracker(args)

frame_id = 0
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 最初のフレームに戻す

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        print("フレームの読み込み終了または失敗")
        break

    frame_id += 1
    img_h, img_w = frame.shape[:2]

    # YOLOv8推論
    results = model(frame)[0]
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        print(f"検出: {model.names[cls_id]}, 信頼度: {conf}, bbox: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
        # 信頼度閾値は0.1に設定（必要に応じて調整）
        if conf < 0.1:
            continue
        # クラス名が 'deer' なら追加（model.namesで名前取得可能）
        if model.names[cls_id] == 'deer':
            detections.append([x1, y1, x2, y2, conf])

        print(f"検出されたバウンディングボックス数: {len(detections)}")

    detections = np.array(detections)
    if len(detections) > 0:
        online_targets = tracker.update(detections, (img_h, img_w), (img_h, img_w))
    else:
        online_targets = []

    # バウンディングボックスとID描画
    for track in online_targets:
        tlwh = track.tlwh
        tid = track.track_id
        x1, y1, w, h = map(int, tlwh)
        cv2.rectangle(frame, (x1, y1), (x1+w, y1+h), (0, 255, 0), 2)
        cv2.putText(frame, f'ID:{tid}', (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # デバッグ出力
    #print(f"[Frame {frame_id}] Size: {frame.shape}, Detections: {len(detections)}")
    print(f"[Frame {frame_id}] Detections: {len(detections)}, Tracked targets: {len(online_targets)}")

    # 結果を保存・表示
    out.write(frame)
    cv2.imshow("Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 解放
cap.release()
out.release()
cv2.destroyAllWindows()
