import os
import sys
import argparse
# retraining ディレクトリへのパスを追加
retraining_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'retraining'))
if retraining_dir not in sys.path:
    sys.path.append(retraining_dir)
import track_video_reid
import main_processor

def run_full_pipeline(video_path, load_version=None, dry_run=False, interactive=True, 
                      conf_thresh=0.4, iou_thresh=0.6, track_buffer=300, match_thresh=0.7, output_dir=None):
    print("===================================================")
    print(f" パイプライン処理を開始します: {video_path}")
    if load_version:
        print(f" 起動オプション: モデル v{load_version} を使用します。")
    if dry_run:
        print(" 起動オプション: ⚠️ DRY RUN (読み取り専用) モードで実行します。")
    print("===================================================")

    # --- ステージ1: 動画分析と画像グループの作成 ---
    print("\n[ステージ1/2] track_video_reid.py を実行中...")
    try:
        filtered_images_path, video_name = track_video_reid.main(
            video_path=video_path, 
            interactive=interactive,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            output_dir=output_dir
        )
        
        if filtered_images_path is None:
            print("❌ ステージ1でエラーが発生し、処理を中断しました。")
            return
            
        print(f"[ステージ1/2] 完了。処理結果のパス: {filtered_images_path}")
    except Exception as e:
        print(f"❌ ステージ1で予期せぬエラーが発生しました: {e}")
        return

    # --- ステージ2: 個体識別とDB登録 ---
    print("\n[ステージ2/2] main_processor.py を実行中...")
    try:
        # main_processor の main を呼び出し、ステージ1の結果を渡す
        main_processor.main(
            input_dir=filtered_images_path, 
            video_name=video_name,
            load_version=load_version,
            dry_run=dry_run,
            interactive=interactive
            )
        print("[ステージ2/2] 完了。")
    except Exception as e:
        print(f"❌ ステージ2で予期せぬエラーが発生しました: {e}")
        return
        
    print("\n===================================================")
    print(" 全てのパイプライン処理が正常に完了しました。")
    print("===================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='鹿の個体識別パイプライン')
    parser.add_argument('--video', type=str, required=True, help='動画ファイルへのパス')
    parser.add_argument('--load_version', type=int, default=None, help='読み込むモデルバージョン')
    parser.add_argument('--dry_run', action='store_true', help='Dry Runモード')
    parser.add_argument('--interactive', type=str, default='True', help='インタラクティブモード(True/False)')
    parser.add_argument('--conf_thresh', type=float, default=0.4, help='検出信頼度閾値')
    parser.add_argument('--iou_thresh', type=float, default=0.6, help='NMS IoU閾値')
    parser.add_argument('--track_buffer', type=int, default=300, help='トラッカーバッファ')
    parser.add_argument('--match_thresh', type=float, default=0.7, help='トラッカーマッチング閾値')
    
    args = parser.parse_args()
    interactive_bool = args.interactive.lower() == 'true'

    run_full_pipeline(
        args.video,
        load_version=args.load_version,
        dry_run=args.dry_run,
        interactive=interactive_bool,
        conf_thresh=args.conf_thresh,
        iou_thresh=args.iou_thresh,
        track_buffer=args.track_buffer,
        match_thresh=args.match_thresh
    )