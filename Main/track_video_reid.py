#track_video_reid.py

import cv2
import numpy as np
from ultralytics import YOLO
import torch
from PIL import Image
from torchvision import transforms
import sys
import os
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import argparse # argparseをインポート
import csv

# sys.pathの設定（モジュールインポート用）
# 実行環境に合わせて適宜調整
script_dir = os.path.dirname(os.path.abspath(__file__)) # D:\New folder\gautam_lab\gautam_lab\Main
root_dir = os.path.dirname(script_dir) # D:\New folder\gautam_lab\gautam_lab

# sys.path に Main と ルート、そして TrackingSystem を追加
sys.path.append(script_dir)
sys.path.append(root_dir)
sys.path.append(os.path.join(script_dir, 'TrackingSystem')) # これで import yolox が通るようになる
# ルートディレクトリも追加 (partCropper用)
root_dir = os.path.abspath(os.path.join(script_dir, '..'))
if root_dir not in sys.path:
    sys.path.append(root_dir)

try:
    from TrackingSystem.yolox.tracker.byte_tracker import BYTETracker
    from ATN_model.model import SimpleCNN, load_model
    from utils.part_cropper import PartCropper
except ImportError as e:
    print(f"❌ エラー: 必要なモジュールが見つかりません。({e})")
    # デバッグ用にsys.pathを表示
    print(f"DEBUG: sys.path = {sys.path}")
    sys.exit(1)

# --- 画像プリプロセス関数 (Re-IDモデル向け) ---
# def preprocess_image(image_pil):
#     """PIL画像をRe-IDモデルの入力テンソルに変換する"""
#     transform = transforms.Compose([
#         transforms.Resize((64, 64)), # ATNモデルの入力サイズに合わせる
#         transforms.ToTensor(),
#     ])
#     return transform(image_pil)

class Args:
    def __init__(self):
        self.track_thresh = 0.4
        self.track_buffer = 300
        self.match_thresh = 0.7
        self.mot20 = False

# --- Re-ID統合トラッカー ---
class ReIDTracker:
    def __init__(self, atn_model, device, frame_size, tracker_args=None):
        if tracker_args is None:
            tracker_args = Args()
        self.tracker = BYTETracker(tracker_args)
        #self.track_features = {} 
        #self.lost_features = {}
        self.unique_id_counter = 0
        self.track_id_to_unique_id = {}
        #self.probationary_tracks = {}
        #self.probationary_period = 5
        #self.reid_dist_thresh = 1.0 
        #self.lost_buffer_frames = 300

    # def _get_feature(self, crop_pil):
    #     img_tensor = preprocess_image(crop_pil).unsqueeze(0).to(self.device)
    #     with torch.no_grad():
    #         feature = self.atn_model(img_tensor)
    #     return feature

    def update(self, detections, frame_pil, frame_id):
        online_targets = self.tracker.update(detections, frame_pil.size[::-1], frame_pil.size[::-1])
        # for track in self.tracker.tracked_stracks:
        #     tid = track.track_id
        #     if tid not in self.track_features: self.track_features[tid] = deque(maxlen=10)
        #     feature = self._get_feature(frame_pil.crop(track.tlbr.astype(int)))
        #     self.track_features[tid].append(feature)
        # for track in self.tracker.lost_stracks:
        #     tid = track.track_id
        #     if tid in self.track_features and self.track_features[tid]:
        #         self.lost_features[tid] = {'features': self.track_features[tid].copy(), 'frame_id': frame_id, 'last_tlbr': track.tlbr}
        #         del self.track_features[tid]
        # for track in self.tracker.tracked_stracks:
        #     if track.is_activated and track.track_id not in self.probationary_tracks:
        #         self.probationary_tracks[track.track_id] = {'features': [], 'start_frame': frame_id, 'track_obj': track}
        # for tid, data in self.probationary_tracks.items():
        #     current_track = next((t for t in self.tracker.tracked_stracks if t.track_id == tid), None)
        #     if current_track:
        #         feature = self._get_feature(frame_pil.crop(current_track.tlbr.astype(int)))
        #         data['features'].append(feature)
        # promoted_tids = []
        # for tid, data in self.probationary_tracks.items():
        #     if frame_id - data['start_frame'] >= self.probationary_period:
        #         promoted_tids.append(tid)
        #         if not data['features']: continue
        #         avg_new_feature = torch.mean(torch.cat(data['features']), dim=0, keepdim=True)
                
        #         best_lost_match, best_active_match = None, None
        #         min_lost_dist, min_active_dist = float('inf'), float('inf')

        #         for lost_id, lost_data in self.lost_features.items():
        #             reid_dist = min([torch.norm(avg_new_feature - f).item() for f in lost_data['features']])
        #             if reid_dist < min_lost_dist:
        #                 min_lost_dist, best_lost_match = reid_dist, lost_id
                
        #         for active_track in self.tracker.tracked_stracks:
        #             active_tid = active_track.track_id
        #             if active_tid == tid or active_tid in self.probationary_tracks: continue
        #             if active_tid in self.track_features and self.track_features[active_tid]:
        #                 avg_active_feature = torch.mean(torch.cat(list(self.track_features[active_tid])), dim=0, keepdim=True)
        #                 reid_dist = torch.norm(avg_new_feature - avg_active_feature).item()
        #                 if reid_dist < min_active_dist:
        #                     min_active_dist, best_active_match = reid_dist, active_tid
                
        #         if best_active_match is not None and min_active_dist < min_lost_dist * 0.8:
        #             best_match_id = best_active_match
        #             min_dist = min_active_dist
        #         else:
        #             best_match_id = best_lost_match
        #             min_dist = min_lost_dist
                
        #         if min_dist < self.reid_dist_thresh and best_match_id in self.track_id_to_unique_id:
        #             unique_id = self.track_id_to_unique_id[best_match_id]
        #             self.track_id_to_unique_id[tid] = unique_id
        #             print(f"✅ Re-ID確定/マージ: TrackID {tid} -> {unique_id}体目 (旧TrackID {best_match_id}) (dist: {min_dist:.4f})")
        #             if best_match_id in self.lost_features: del self.lost_features[best_match_id]
        #         else:
        #             self.unique_id_counter += 1
        #             self.track_id_to_unique_id[tid] = self.unique_id_counter
        #             print(f"✨ 新規個体を確定: TrackID {tid} を {self.unique_id_counter} 体目として登録します。")

        # for tid in promoted_tids:
        #     if tid in self.probationary_tracks: del self.probationary_tracks[tid]
        # expired_ids = [tid for tid, data in self.lost_features.items() if (frame_id - data['frame_id']) > self.lost_buffer_frames]
        # for tid in expired_ids:
        #     if tid in self.lost_features: del self.lost_features[tid]
        # 1. 現在フレームで有効なByteTrack IDのセットを取得
        current_track_ids = {t.track_id for t in online_targets}

        # 2. マップの整理: ByteTrackが破棄したIDをマップから削除
        terminated_ids = []
        for mapped_tid in self.track_id_to_unique_id:
            if mapped_tid not in current_track_ids:
                terminated_ids.append(mapped_tid)
        
        for tid in terminated_ids:
            del self.track_id_to_unique_id[tid]

        # 3. 永続IDの割り当て
        for track in online_targets:
            tid = track.track_id
            
            # 4. ByteTrack IDがマップにない場合 (新規検出 or ID再利用)
            if tid not in self.track_id_to_unique_id:
                # 新しい永続IDを割り当てる
                self.unique_id_counter += 1
                self.track_id_to_unique_id[tid] = self.unique_id_counter
                print(f"✨ 新規IDを検出: ByteTrack ID {tid} -> 永続ID {self.unique_id_counter} を割り当てます。")

            # 5. 永続IDをトラックに設定
            track.unique_id = self.track_id_to_unique_id[tid]

        return online_targets

# --- ユーザー設定箇所 ---
#VIDEO_PATH = r"/app/Test_Data/test_videos/deer_sample_video_2.mp4"
# Docker向けの絶対パスから相対パスに変更
DETECTION_MODEL_PATH = os.path.abspath(os.path.join(script_dir, '..', 'partCropper', 'weights2.pt'))
REID_MODEL_PATH = os.path.abspath(os.path.join(script_dir, 'ATN_model', 'model_final.pth'))
#結果を保存するベースフォルダ
OUTPUT_BASE_DIR = 'output_detected' 
#切り出した画像を保存するかどうか (True/False)
SAVE_CROPPED_IMAGES = True
OUTPUT_FILENAME = 'detected_pipeline_result.mp4'
PROCESS_INTERVAL_SECONDS = 0.5
OCCLUSION_THRESHOLD = 0.1 #かぶりの閾値
# 個体間の最小距離閾値 (ピクセル単位)
MIN_ANCHOR_DISTANCE_PIXELS = 150

def save_tracking_plot(output_filename, trajectories, frame_size):
    """
    軌跡データをアニメーション動画(.mp4)として保存する。
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 全ての軌跡から最大のフレーム番号を取得
    max_frame = 0
    for uid, data in trajectories.items():
        if data['frames']:
            max_frame = max(max_frame, max(data['frames']))
    
    if max_frame == 0:
        print("\n❌ 軌跡データがないため、アニメーションを作成できません。")
        plt.close()
        return

    unique_ids = sorted(trajectories.keys())
    colors = plt.cm.jet(np.linspace(0, 1, len(unique_ids)))
    # IDと色をマッピング
    color_map = {uid: colors[i] for i, uid in enumerate(unique_ids)}
    
    # アニメーションの各フレームを更新する関数
    def update(frame_num):
        ax.clear() # 前回の描画をクリア
        
        # タイトルに現在のフレーム番号を表示
        ax.set_title(f'Tracking Trajectories (Current Frame: {frame_num}/{max_frame})')
        
        has_labels = False
        for uid in unique_ids:
            data = trajectories.get(uid)
            if not data or not data['frames']:
                continue
            
            # ... (座標抽出ロジック)
            indices = [i for i, f in enumerate(data['frames']) if f <= frame_num]
            if not indices:
                continue
                
            x_coords_current = [data['positions'][i][0] for i in indices]
            y_coords_current = [data['positions'][i][1] for i in indices]
            
            color = color_map[uid]
            
            # 1. 軌跡の線を描画
            ax.plot(x_coords_current, y_coords_current, color=color, alpha=0.4, label=f'ID {uid}')
            has_labels = True
            
            # 2. スタート地点
            ax.scatter(data['positions'][0][0], data['positions'][0][1], 
                       color=color, marker='*', edgecolors='black', 
                       s=200, zorder=10)

            # 3. 現在の先端
            end_marker = 'p' if len(x_coords_current) > 1 else '*'
            ax.scatter(x_coords_current[-1], y_coords_current[-1], 
                       color=color, marker=end_marker, edgecolors='black', 
                       s=200, zorder=10)

        # プロットの境界線を設定
        ax.set_xlim(0, frame_size[0])
        ax.set_ylim(frame_size[1], 0)
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        if has_labels:
            ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3) # グリッドの透明度を調整

    # アニメーションの生成
    # フレームを間引いて生成を高速化 (例: 5フレームごと)
    animation_frames = range(0, max_frame + 1, 5) 
    
    ani = animation.FuncAnimation(fig, update, frames=animation_frames, blit=False, interval=50) # intervalでフレーム間隔を設定
    
    # 保存パス (mp4に変更)
    # output_filename は 'output_reid_tracked.mp4' なので、Mainディレクトリ直下に保存される
    plot_path = os.path.join(os.path.dirname(output_filename), 'trajectory_animation.mp4')
    
    print(f"\n⏳ 軌跡アニメーションの生成を開始します (全 {len(animation_frames)} フレーム)...")
    try:
        # ffmpegライターで保存 (fps=15: 1秒間に15フレーム)
        ani.save(plot_path, writer='ffmpeg', fps=15, dpi=150) # dpiを上げて画質を向上
        print(f"\n✅ ID別追跡アニメーションを保存しました: {plot_path}")
    except Exception as e:
        print(f"\n❌ アニメーションの保存中にエラーが発生しました: {e}")
        print("  (ffmpegがインストールされているか、パスが通っているか確認してください)")
    
    plt.close()

def calculate_overlap_area(box1, box2):
    """2つのバウンディングボックスの重なっている領域の面積を計算する"""
    x1_inter, y1_inter = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2_inter, y2_inter = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
    return inter_area

def main(video_path, interactive=True, conf_thresh=0.4, iou_thresh=0.6, 
         track_buffer=300, match_thresh=0.7, output_dir=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    if output_dir is None:
        output_dir = os.path.join(OUTPUT_BASE_DIR, video_name)
    
    # Define final paths
    final_video_output = os.path.join(output_dir, OUTPUT_FILENAME)
    all_frames_dir = os.path.join(output_dir, 'all_extracted_images')
    filtered_frames_dir = os.path.join(output_dir, 'filtered_images')
    
    os.makedirs(all_frames_dir, exist_ok=True)
    os.makedirs(filtered_frames_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ エラー: 動画ファイルが開けません: {video_path}")
        return None, video_name

    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS); total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps == 0: fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(final_video_output, fourcc, fps, (width, height))

    print(f"  > 結果は '{output_dir}' に保存されます。")

    print("⏳ モデルを読み込み中...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detection_model = YOLO(DETECTION_MODEL_PATH).to(device)
    part_cropper = PartCropper(model_path=DETECTION_MODEL_PATH)
    # Ensure part_cropper model is also on correct device
    if part_cropper.model:
        part_cropper.model.to(device)
    
    print(f"✅ モデルの読み込みが完了しました (Device: {device})")

    # --- トラッカー初期化 ---
    tracker_args = Args()
    tracker_args.track_buffer = track_buffer
    tracker_args.match_thresh = match_thresh
    tracker_args.track_thresh = conf_thresh # Use same conf for tracker entry
    
    reid_tracker = ReIDTracker(atn_model=None, device=device, frame_size=(width, height), tracker_args=tracker_args)

    frame_id = 0
    last_processed_time = -PROCESS_INTERVAL_SECONDS
    trajectories = {}
    
    max_simultaneous_deer = 0
    anchor_candidates = [] # [(frame_id, [id1, id2...]), ...]

    image_save_queue = []
    
    print("\n--- 追跡処理を開始します ---")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("\n動画の処理が完了しました。")
            break

        frame_id += 1
        current_time_sec = frame_id / fps
        
        if (current_time_sec - last_processed_time) < PROCESS_INTERVAL_SECONDS:
            if 'online_targets' in locals():
                for track in online_targets:
                    tlwh, unique_id = track.tlwh, track.unique_id
                    x1, y1, w, h = map(int, tlwh)
                    cv2.rectangle(frame, (x1, y1), (x1+w, y1+h), (0, 165, 255), 2)
                    cv2.putText(frame, f'ID:{unique_id}', (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            out.write(frame)
            continue
        
        last_processed_time = current_time_sec
        print(f"  > フレーム {frame_id}/{total_frames} を処理中... ({current_time_sec:.1f}秒地点)")

        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        all_parts = part_cropper.detect_parts(frame_pil)
        deer_detections = [p for p in all_parts if p['name'] == 'deer' and p['conf'] > conf_thresh]

        if not deer_detections:
            # ... (シカがいない場合の処理、変更なし) ...
            continue

        # --- ★★★ NMSロジックを有効化 ★★★
        from torchvision.ops import nms as apply_nms
        boxes = torch.tensor([p['box'] for p in deer_detections], dtype=torch.float32)
        scores = torch.tensor([p['conf'] for p in deer_detections], dtype=torch.float32)
        # NMSを実行
        indices = apply_nms(boxes, scores, iou_threshold=iou_thresh) 
        # NMSを通過した検出結果のみを残す
        filtered_deer_detections = [deer_detections[i] for i in indices]
        if not filtered_deer_detections: continue
        # NMS通過後の検出結果をトラッカーに渡す
        detections_for_tracker = np.array([[*p['box'], p['conf']] for p in filtered_deer_detections])

        #detections_for_tracker = np.array([[*p['box'], p['conf']] for p in deer_detections])
        online_targets = reid_tracker.update(detections_for_tracker, frame_pil, frame_id)

        # 追跡された各個体のかぶりをチェック
        for i, track_a in enumerate(online_targets):
            is_occluded = False
            box_a = track_a.tlbr
            area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
            if area_a == 0: continue

            # 他の個体(track_b)と重なっていないかチェック
            for j, track_b in enumerate(online_targets):
                if i == j: continue
                
                # ここでは簡単化のため、他の個体の「全身」との重なりをチェック
                box_b = track_b.tlbr
                overlap_area = calculate_overlap_area(box_a, box_b)
                
                if overlap_area / area_a > OCCLUSION_THRESHOLD:
                    is_occluded = True
                    break
            
            # 軌跡情報とキューへの追加
            unique_id = track_a.unique_id
            if isinstance(unique_id, int):
                if unique_id not in trajectories:
                    trajectories[unique_id] = {'frames': [], 'positions': []}
                trajectories[unique_id]['frames'].append(frame_id)
                x1, y1, w, h = track_a.tlwh
                trajectories[unique_id]['positions'].append((x1 + w/2, y1 + h/2))

                if SAVE_CROPPED_IMAGES:
                    image_save_queue.append({
                        'frame_id': frame_id,
                        'unique_id': unique_id,
                        'bbox': track_a.tlbr.astype(int),
                        'is_occluded': is_occluded # ★判定結果を追加★
                    })
        active_ids_this_frame = {t.unique_id for t in online_targets if isinstance(t.unique_id, int)}
        for track in online_targets:
            x1, y1, w, h = map(int, track.tlwh)
            cv2.rectangle(frame, (x1, y1), (x1+w, y1+h), (0, 165, 255), 2)
            cv2.putText(frame, f'ID:{track.unique_id}', (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        # 最大検出数が更新されたら、候補をリセットして追加 
        if len(active_ids_this_frame) > max_simultaneous_deer:
            max_simultaneous_deer = len(active_ids_this_frame)
            anchor_candidates = [(frame_id, list(active_ids_this_frame))]
        # 最大検出数と同じなら、候補を追加 
        elif len(active_ids_this_frame) == max_simultaneous_deer and max_simultaneous_deer > 0:
            anchor_candidates.append((frame_id, list(active_ids_this_frame)))

        out.write(frame)

    cap.release()
    out.release()
    print(f"\n✅ 追跡結果を '{OUTPUT_FILENAME}' に保存しました。")
    
    print("\n--- 追跡IDのグループ化処理を開始 ---")
    
    if not trajectories or max_simultaneous_deer == 0:
        print("  > 追跡データが不足しているため、グループ化をスキップします。")
        groups = []
    else:
        # 1. 全軌跡の情報を計算 & ID乗っ取り検知
        outlier_ids = set()
        x_move_thresh, y_move_thresh = 260, 230
        for uid, data in trajectories.items():
            data['start_frame'] = min(data['frames'])
            data['end_frame'] = max(data['frames'])
            data['start_pos'] = data['positions'][0]
            data['end_pos'] = data['positions'][-1]
            for i in range(1, len(data['positions'])):
                p1, p2 = np.array(data['positions'][i-1]), np.array(data['positions'][i])
                dx, dy = abs(p1[0] - p2[0]), abs(p1[1] - p2[1])
                if dx > x_move_thresh or dy > y_move_thresh:
                    print(f"  > ⚠️ ID乗っ取り検知: ID {uid} は異常な移動のため除外 (dx:{dx:.0f}, dy:{dy:.0f})")
                    outlier_ids.add(uid)
                    break

        # 2. 信頼できるアンカーを探す
        anchor_ids_at_max = []
        for frame, ids in anchor_candidates:
            is_clean = True
            for uid in ids:
                if uid in outlier_ids:
                    is_clean = False
                    break
            if is_clean:
                anchor_ids_at_max = ids
                print(f"  > 信頼できるアンカーを発見 (フレーム {frame}): {anchor_ids_at_max}")
                break
        
        if not anchor_ids_at_max:
            print("  > ⚠️ 信頼できるアンカーが見つかりませんでした。")
            # フォールバックとして、外れ値でない最初のIDをアンカーにする
            clean_ids = set(trajectories.keys()) - outlier_ids
            if clean_ids:
                anchor_ids_at_max = [min(clean_ids)]
                max_simultaneous_deer = 1 # 最低保証数を1に修正
            else:
                anchor_ids_at_max = []

        # 3. 軌跡の連結処理
        routes = [{'ids': {anchor_id}, 'trajectory': trajectories[anchor_id]} for anchor_id in anchor_ids_at_max]
        remaining_ids = set(trajectories.keys()) - set(anchor_ids_at_max) - outlier_ids
        
        for _ in range(len(remaining_ids)):
            processed_in_this_loop = set()
            # 過去へ遡る
            for uid in sorted([r for r in remaining_ids if r < min(anchor_ids_at_max)], reverse=True):
                min_score, best_route = float('inf'), None
                for route in routes:
                    # --- ★ 修正ロジック (過去) ★ ---
                    # ルート内の全ID (rid) の start_frame の最小値（＝ルート全体の開始時刻）を取得
                    route_start_time = min(trajectories[rid]['start_frame'] for rid in route['ids'])
                    time_diff = route_start_time - trajectories[uid]['end_frame']
                    if time_diff <= 0 or time_diff > (fps * 10): continue

                    # ルート内で最も早く開始したID (earliest_rid) を見つける
                    earliest_rid = min(route['ids'], key=lambda rid: trajectories[rid]['start_frame'])
                    
                    # そのIDの開始位置と、uidの終了位置で距離を計算
                    dist = np.linalg.norm(np.array(trajectories[earliest_rid]['start_pos']) - np.array(trajectories[uid]['end_pos']))
                    score = dist * 4 + time_diff
                    if score < min_score: min_score, best_route = score, route
                if best_route is not None and min_score < (width * 0.8):
                    print(f"  > [過去] 軌跡を連結: ID {uid} -> グループ {best_route['ids']} (score: {min_score:.2f})")
                    best_route['ids'].add(uid)
                    processed_in_this_loop.add(uid)
            remaining_ids -= processed_in_this_loop
            if not processed_in_this_loop and remaining_ids: pass
            else: continue

            # 未来へ進む
            for uid in sorted(list(remaining_ids)):
                min_score, best_route = float('inf'), None
                # --- デバッグ用プリント ---
                if uid == 5: # ID 5 の時だけ詳細表示
                    print(f"\n--- DEBUG: Processing ID {uid} ---")
                for route in routes:
                    # --- ★ 修正ロジック (未来) ★ ---
                    # ルート内の全ID (rid) の end_frame の最大値（＝ルート全体の最終時刻）を取得
                    route_end_time = max(trajectories[rid]['end_frame'] for rid in route['ids'])
                    time_diff = trajectories[uid]['start_frame'] - route_end_time
                    if time_diff <= 0 or time_diff > (fps * 10): continue
                    
                    # ルート内で最も遅く終了したID (latest_rid) を見つける
                    latest_rid = max(route['ids'], key=lambda rid: trajectories[rid]['end_frame'])

                    # そのIDの終了位置と、uidの開始位置で距離を計算
                    dist = np.linalg.norm(np.array(trajectories[latest_rid]['end_pos']) - np.array(trajectories[uid]['start_pos']))
                    # --- ★ 修正ここまで ★ ---
                    score = dist * 4 + time_diff

                    # --- ★★★ デバッグ用プリントを追加 ★★★
                    if uid == 5:
                        print(f"  Route {route['ids']}: dist={dist:.2f}, time_diff={time_diff}, score={score:.2f}")

                    if score < min_score: min_score, best_route = score, route
                # --- ★★★ デバッグ用プリントを追加 ★★★
                if uid == 5 and best_route is not None:
                     print(f"  --> Best Route for ID 5: {best_route['ids']} (Min Score: {min_score:.2f})")
                
                if best_route is not None and min_score < (width * 0.8):
                    print(f"  > [未来] 軌跡を連結: ID {uid} -> グループ {best_route['ids']} (score: {min_score:.2f})")
                    best_route['ids'].add(uid)
                    processed_in_this_loop.add(uid)

            remaining_ids -= processed_in_this_loop
            if not processed_in_this_loop: break
        
        groups = [sorted(list(r['ids'])) for r in routes]
        final_outliers = remaining_ids.union(outlier_ids)

    print("\n--- 追跡サマリー ---")
    print(f"  > 同時に観測された最大個体数 (最低保証数): {max_simultaneous_deer}")
    print(f"  > 検出された最終的な個体数: {len(groups)}")
    for i, group in enumerate(groups):
        print(f"  > グループ {i+1}: {group}")
    if final_outliers:
        print(f"  > ⚠️ 連結できなかったID (外れ値): {sorted(list(final_outliers))}")
        
    if trajectories:
        # ユーザーにアニメーション生成を実行するか確認
        if interactive:
            user_input = input("\n軌跡アニメーションを生成しますか？ (y/n): ").strip().lower()
        else:
            # パイプライン実行時は自動で生成する
            user_input = 'y'
        
        if user_input == 'y':
            # 軌跡データをプロット
            save_tracking_plot(final_video_output, trajectories, frame_size=(width, height))
        else:
            # 'n' またはそれ以外が入力された場合はスキップ
            print("軌跡アニメーションの生成をスキップしました。")
    if SAVE_CROPPED_IMAGES and image_save_queue:
        print("\n--- グループごとの画像保存処理を開始 ---")

        # unique_id がどの group に属するかをマッピングする辞書を作成
        unique_id_to_group_id = {}
        for i, group in enumerate(groups):
            for unique_id in group:
                unique_id_to_group_id[unique_id] = i + 1

        # 動画を再度開く
        cap = cv2.VideoCapture(video_path)
        current_frame = -1
        frame_cache = None
        saved_count = 0

        total_extracted, total_filtered = 0, 0
        for item in sorted(image_save_queue, key=lambda x: x['frame_id']):
            uid = item['unique_id']
            # グループ化されたID（外れ値ではない）のみを対象とする
            if uid not in unique_id_to_group_id:
                continue   
            group_id = unique_id_to_group_id[uid]
            frame_to_read = item['frame_id']
            if frame_to_read != current_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_to_read - 1)
                ret, frame = cap.read()
                if not ret:
                    continue
                frame_cache = frame
                current_frame = frame_to_read
            x1, y1, x2, y2 = item['bbox']   
            cropped_img = frame_cache[y1:y2, x1:x2]
            if cropped_img.shape[0] < 20 or cropped_img.shape[1] < 20:
                continue
            cropped_pil = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
            # 保存先フォルダを作成
            # 1. 全ての画像を保存
            group_all_dir = os.path.join(all_frames_dir, f"group_{group_id}")
            os.makedirs(group_all_dir, exist_ok=True)
            save_path_all = os.path.join(group_all_dir, f"uid{uid}_frame{current_frame:05d}.png")
            cropped_pil.save(save_path_all)
            total_extracted += 1

            # 2. かぶりのない有効な画像のみを別フォルダに保存
            if not item['is_occluded']:
                group_filtered_dir = os.path.join(filtered_frames_dir, f"group_{group_id}")
                os.makedirs(group_filtered_dir, exist_ok=True)
                save_path_filtered = os.path.join(group_filtered_dir, f"uid{uid}_frame{current_frame:05d}.png")
                cropped_pil.save(save_path_filtered)
                total_filtered += 1
        cap.release()
        print(f"  > ✅ 全 {total_extracted} 枚の画像を抽出し、うち {total_filtered} 枚を有効な画像として保存しました。")
    
    print("\n--- 全ての処理が完了しました ---")

    # ☆☆☆ ここから追跡評価CSVの記録ロジックを追記 ☆☆☆
    
    # 1. 収集したデータを取得
    video_duration_sec = total_frames / fps
    
    # 'reid_tracker' (ReIDTrackerクラスのインスタンス) から unique_id_counter を取得
    # (※V5の永続IDマッピング版の reid_tracker を使っている場合)
    id_generation_count = reid_tracker.unique_id_counter 

    # 2. 保存先ファイル (/Main/tracking_evaluation.csv)
    #    (track_video_reid.py は Main/ にあるので、'tracking_evaluation.csv'だけでOK)
    csv_path = "tracking_evaluation.csv" 
    file_exists = os.path.isfile(csv_path)

    # 3. CSVに追記
    try:
        with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
            # CSVのヘッダーを定義
            fieldnames = ['load_version','動画名', '動画時間(秒)', 'ID生成数', 'IDスイッチ回数(手動)']
            writer = csv.DictWriter(f, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader() # ファイルがなければヘッダーを書き込む

            writer.writerow({
                'load_version':'',
                '動画名': video_name,
                '動画時間(秒)': f"{video_duration_sec:.2f}",
                'ID生成数': id_generation_count,
                'IDスイッチ回数(手動)': '' # 👈 あなたが手動で入力する欄
            })
        
        print(f"✅ 追跡評価データを '{csv_path}' に追記しました。")
        print("   (注: 'IDスイッチ回数'は output_reid_tracked.mp4 を確認し、CSVに手動で入力してください)")

    except Exception as e:
        print(f"❌ 追跡評価データのCSV保存中にエラーが発生しました: {e}")
    return filtered_frames_dir, video_name

if __name__ == "__main__":
    # コマンドラインから --video 引数を受け取る
    parser = argparse.ArgumentParser(description='動画から鹿を追跡し、画像グループを作成します。')
    parser.add_argument('--video', type=str, required=True, help='処理対象の動画ファイルへのパス')
    args = parser.parse_args()

    # main関数を呼び出す
    main(video_path=args.video)
