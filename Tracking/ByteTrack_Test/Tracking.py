from ultralytics import YOLO
from yolox.tracker.byte_tracker import BYTETracker
import cv2
import numpy as np
import os

# トラッカー設定クラス
class TrackerArgs:
    def __init__(self):
        self.track_thresh = 0.5       # 検出スコアの閾値
        self.track_buffer = 30        # フレーム間隔バッファ
        self.match_thresh = 0.8       # マッチングの閾値
        self.aspect_ratio_thresh = 1.6
        self.min_box_area = 10
        self.mot20 = False            # MOT20 モードかどうか

args = TrackerArgs()

# YOLOv8-nanoモデル読み込み（シカ用学習済み weightsパスに変更してね）
model = YOLO(r'/app/Study/Yolo_Test/runs/detect/train3/weights/best.pt')

# ByteTrack初期化（args と動画30FPS想定）
tracker = BYTETracker(args, frame_rate=30)

# 画像読み込み
img_path = r'/app/Test_Data/test_images/deer_An_Abl_Fn_Gn.png'
img = cv2.imread(img_path)

# YOLO推論
results = model(img, imgsz=640, iou=0.6, conf=0.1)

frame_id = 1  # 画像なので固定で1

detections = []

#----------複数検知------------
for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0]
        print(f'検出: {model.names[cls_id]}, 信頼度: {conf:.2f}, bbox: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})')
        if conf >= 0.1 and model.names[cls_id] == 'deer':
            det = [x1.item(), y1.item(), x2.item(), y2.item(), conf]
            print("追加する検出:", det)
            detections.append(det)

print(f'Detectionsのリスト長: {len(detections)}')
print(f'Detectionsの内容:\n{detections}')

detections = np.array(detections)
print(f'np.arrayの形状: {detections.shape}')
#-------------------------------

# ByteTrackトラッキング更新
#online_targets = tracker.update(detections, None, frame_id)
# img の高さ・幅（タプル）を第2、第3引数に渡します
img_h, img_w = img.shape[:2]
# update(output_results, img_info, frame_id)
online_targets = tracker.update(detections, (img_h, img_w), (img_h, img_w))
# 結果表示
print(f'Detections: {len(detections)}')
print(f'Tracked targets: {len(online_targets)}')
for t in online_targets:
    print(f'→ ID: {t.track_id}, bbox: {t.tlwh}')
    track_id = t.track_id
    x, y, w, h = t.tlwh  # ByteTrackの bbox (top-left x, y, width, height)

    # バウンディングボックス描画
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
    cv2.putText(img, f'ID:{track_id}', (int(x), int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# ウィンドウ表示を使わず画像保存
os.makedirs("output", exist_ok=True)  # 出力先ディレクトリ作成（なければ）
output_path = os.path.join("output", "tracked_image.jpg")
cv2.imwrite(output_path, img)
print(f"✅ トラッキング画像を保存しました: {output_path}")

