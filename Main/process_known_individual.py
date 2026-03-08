# ファイル名: process_known_individual.py
# 説明: 編集済みの単一個体動画を入力として受け取り、YOLOを用いて全フレームから個体を抽出し、
#       その後 main_processor.py を実行して個体の特徴点抽出とDB生成を行うパイプラインスクリプト。
import os
import argparse
import cv2
from PIL import Image
from ultralytics import YOLO
import shutil
import sys
# retraining ディレクトリへのパスを追加
retraining_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'retraining'))
if retraining_dir not in sys.path:
    sys.path.append(retraining_dir)
import main_processor


# --- 設定 ---
# 他のスクリプトで使っている物体検出用のYOLOモデルを指定してください
# ※PartCropper用やセグメンテーション用ではなく、物体"検出"用です
DETECTION_MODEL_PATH = r'/app/PartCropper/weights1.pt'
OUTPUT_BASE_DIR = "grouped_output"
# --- 設定ここまで ---

def process_single_individual_video(video_path):
    print("===================================================")
    print(f" 単一個体動画の処理を開始します: {video_path}")
    print("===================================================")

    # --- ステージ1: 全フレームから個体を抽出し、単一グループに保存 ---
    print("\n[ステージ1/2] 全フレームから個体を抽出中...")
    
    try:
        model = YOLO(DETECTION_MODEL_PATH)
    except Exception as e:
        print(f"❌ 検出モデルの読み込みに失敗しました: {e}")
        return

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # main_processor.py に渡すためのフォルダ構造を作成
    output_dir = os.path.join(OUTPUT_BASE_DIR, video_name, "filtered_images")
    group_dir = os.path.join(output_dir, "group_1")

    # 既存のフォルダがあれば一度削除して作り直す
    if os.path.exists(os.path.join(OUTPUT_BASE_DIR, video_name)):
        shutil.rmtree(os.path.join(OUTPUT_BASE_DIR, video_name))
    os.makedirs(group_dir)

    cap = cv2.VideoCapture(video_path)
    # ★★★ 1. 動画のFPSを取得 ★★★
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not total_frames:
        print("❌ 動画の情報を取得できませんでした。ファイルが破損している可能性があります。")
        cap.release()
        return
        
    duration_seconds = total_frames / fps
    
    # ★★★ 2. 目標枚数からフレーム間隔を自動計算 ★★★
    TARGET_IMAGE_COUNT = 100 # 目標とする画像枚数
    
    # 必要なフレーム間隔を計算 (例: 3000フレームで100枚なら30フレームごと)
    frame_interval = int(total_frames / TARGET_IMAGE_COUNT)
    # 動画が短すぎて間隔が0になるのを防ぐ
    frame_interval = max(1, frame_interval) 
    
    print(f"ℹ️  動画情報: 長さ {duration_seconds:.1f}秒 / {total_frames}フレーム / {fps:.1f} FPS")
    print(f"ℹ️  目標 {TARGET_IMAGE_COUNT}枚の画像を抽出するため、約 {frame_interval} フレームごとに処理します。")
    
    frame_count = 0
    saved_image_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # ★★★ 3. 計算された間隔でフレームをスキップ ★★★
        if frame_count % frame_interval != 0:
            continue
            
        print(f"Processing frame: {frame_count} / {total_frames}")
        # YOLOで検出
        results = model(frame, verbose=False, conf=0.4)
        
        for result in results:
            if len(result.boxes) > 0:
                # 最も信頼度が高いものを1つだけ使用
                best_box_idx = result.boxes.conf.argmax()
                box = result.boxes.xyxy[best_box_idx].cpu().numpy().astype(int)
                
                # BGR (cv2) から RGB (PIL) に変換してクロップ
                cropped_img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).crop(box)
                
                # 画像を保存
                save_path = os.path.join(group_dir, f"frame_{frame_count:05d}.png")
                cropped_img_pil.save(save_path)
                saved_image_count += 1

    cap.release()
    print(f"[ステージ1/2] 完了。{saved_image_count}枚の画像を '{group_dir}' に保存しました。")
    
    # --- ステージ2: main_processor.py を実行 ---
    print("\n[ステージ2/2] main_processor.py を実行中...")
    try:
        main_processor.main(input_dir=output_dir, video_name=video_name)
        print("[ステージ2/2] 完了。")
    except Exception as e:
        print(f"❌ ステージ2で予期せぬエラーが発生しました: {e}")
        return
        
    print("\n===================================================")
    print(" 全ての処理が正常に完了しました。")
    print("===================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='単一個体動画処理パイプライン')
    parser.add_argument('--video', type=str, required=True, help='処理対象の編集済み動画ファイルへのパス')
    args = parser.parse_args()

    process_single_individual_video(args.video)