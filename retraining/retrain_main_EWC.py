# ファイル名: /app/retraining/retrain_main_EWC.py

import torch, os, sys
from torch.utils.data import DataLoader
from collections import Counter # ログ出力用
import matplotlib.pyplot as plt # グラフ描画用
from datetime import datetime # ファイル名用
import argparse

import config
import database 
from dataset import RetrainingTripletDataset, get_transforms
from model import load_or_initialize_model
import time # ★ 時間計測モジュールをインポート ★
import numpy as np

# ★★★ EWC専用のトレーナーをインポート ★★★
try:
    from trainer_EWC import run_training_ewc 
except ImportError:
    print("❌ エラー: trainer_EWC.py が見つかりません。")
    sys.exit(1)
    
# ★★★ retrain_main.py (V4) からグラフ保存関数をコピー ★★★
def save_loss_curve(loss_history, model_version, new_individual_names):
    """学習曲線グラフを保存 (バージョン別フォルダ)"""
    if not loss_history:
        print("⚠️ 損失履歴がないため、学習曲線グラフの保存をスキップします。")
        return
    version_dir = os.path.join(config.RESULT_DIR, f"{config.MODEL_VERSION_PREFIX}{model_version}")
    os.makedirs(version_dir, exist_ok=True) 
    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_names_str = "_".join(sorted(new_individual_names)) if new_individual_names else "init"
    filename = f"loss_curve_{config.MODEL_VERSION_PREFIX}{model_version}_trained_{new_names_str}_{timestamp_file}.png"
    save_path = os.path.join(version_dir, filename) 
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker='o', linestyle='-')
    plt.title(f"Training Loss Curve (EWC) - Model v{model_version} trained {new_names_str}")
    plt.xlabel("Epoch")
    plt.ylabel("Average EWC Total Loss")
    plt.grid(True)
    plt.tight_layout()
    try:
        plt.savefig(save_path)
        print(f"✅ 学習曲線グラフを '{save_path}' に保存しました。")
    except Exception as e:
        print(f"❌ 学習曲線保存エラー: {e}")
    plt.close() 

# ★★★ evaluator.py から評価関数をインポート ★★★
try:
    from evaluator import build_gallery, evaluate_accuracy_detailed, write_evaluation_csv, save_confusion_matrix, visualize_features_tsne
except ImportError:
    print("❌ エラー: evaluator.py が見つかりません。")
    sys.exit(1)

# ★ EWC用のハイパーパラメータ
EWC_LAMBDA = 10000.0 # EWCの罰則の強さ (要調整)

def main(args):
    # ★★★ 処理時間計測開始 ★★★
    start_time = time.time()
    print("===== 再学習プロセス (V5 - EWC) を開始します =====")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Using device: {device}")
    
    # --- モデルバージョンの決定 ---
    current_version = database.get_latest_model_version()
    new_version = current_version + 1
    print(f"現在のモデルバージョン: v{current_version}, 今回学習後のバージョン: v{new_version}")

    # 1. 学習対象の決定
    untrained_individuals = database.get_untrained_individuals(); trained_ids = database.get_trained_individuals()
    if not untrained_individuals and not args.force_retrain: 
        print("未学習個体なし。スキップします。(強制実行する場合は --force_retrain を使用)"); print("===== 完了 ====="); return
    new_ids = [ind['id'] for ind in untrained_individuals]; new_names = [ind['name'] for ind in untrained_individuals]
    print(f"新規: {new_names} ({new_ids})"); print(f"旧 (FIM計算用): {trained_ids}")

    # 2. データパスの取得 (EWC専用)
    train_transforms = get_transforms(is_train=True)

    print("--- 戦略: EWC (正則化) を実行 ---")
    
    # 1. 新規タスク用データローダー (deer11-15)
    try:
        image_paths_new = database.get_image_paths_for_training(
            new_individual_ids=new_ids,
            old_individual_ids=[], # EWCでは旧個体を学習データに混ぜない
            representative_count=0,
            part_sample_count=0
        )
        dataset_new_task = RetrainingTripletDataset(image_paths_new, transform=train_transforms)
        dataloader_new_task = DataLoader(dataset_new_task, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, drop_last=False)
    except ValueError as e:
        print(f"❌ 新規タスクのデータ取得エラー: {e}")
        return

    # 2. 旧タスク用データローダー (FIM計算用, deer1-10)
    try:
        image_paths_old = database.get_all_original_image_paths(
            individual_ids=trained_ids
        )
        dataset_old_task = RetrainingTripletDataset(image_paths_old, transform=train_transforms)
        dataloader_old_task = DataLoader(dataset_old_task, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, drop_last=False)
    except ValueError as e:
        print(f"❌ 旧タスク (FIM用) のデータ取得エラー: {e}")
        return

    # 4. モデル準備 (V3をロード)
    load_path = config.MODEL_LOAD_PATH # デフォルトはV3 (model_final.pth)
    if args.load_version is not None:
        archive_filename = f"model_{config.MODEL_VERSION_PREFIX}{args.load_version}.pth"
        load_path = os.path.join(config.MODEL_ARCHIVE_DIR, archive_filename)
        print(f"指定されたバージョン v{args.load_version} を '{load_path}' から読み込みます。")
        if not os.path.exists(load_path):
            print(f"❌ エラー: 指定されたモデルバージョンファイルが見つかりません: {load_path}")
            print("===== 中断 ====="); return
            
    model = load_or_initialize_model(load_path, device, config.FEATURE_DIM)

    # ★ GPUメモリ使用量の計測開始
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    # 5. トレーニング実行 (EWC)
    loss_history, fim_duration, overall_avg_fps = run_training_ewc(
        model=model,
        dataloader_new_task=dataloader_new_task, 
        dataloader_old_task=dataloader_old_task, 
        num_epochs=config.NUM_EPOCHS,
        learning_rate=config.LEARNING_RATE,
        margin=config.TRIPLET_MARGIN,
        device=device,
        save_path=config.MODEL_SAVE_PATH,
        ewc_lambda=EWC_LAMBDA, 
        model_version=new_version
    )

    # 6. モデルバージョン更新
    database.save_new_model_version(new_version)
    print(f"モデルバージョンが v{new_version} に更新されました。")

    # 7. 学習曲線グラフを保存
    save_loss_curve(loss_history, new_version, new_names)

    # 8. 評価実行と結果保存
    all_ids_after_training = trained_ids + new_ids
    gallery_features, gallery_labels = build_gallery(model, device, all_ids_after_training)
    if gallery_features is not None and gallery_labels is not None: 
        eval_results, confusion_matrices = evaluate_accuracy_detailed(model, device, gallery_features, gallery_labels, all_ids_after_training)
        if eval_results:
            write_evaluation_csv(eval_results, new_version, new_names)
            save_confusion_matrix(confusion_matrices, gallery_labels, new_version, new_names)
        visualize_features_tsne(model, device, all_ids_after_training, new_version, new_names)
    else:
        print("ギャラリーが構築できなかったため、評価と可視化をスキップします。")

    # 9. 学習済みフラグ更新
    database.mark_individuals_as_trained(new_ids)

    print("===== 再学習プロセス (V5 - EWC) が正常に完了しました =====")

    # ★★★ 処理時間計測終了と表示 ★★★
    end_time = time.time()
    duration = end_time - start_time
    # ★ ピークGPUメモリ使用量の計測終了
    peak_memory_mb = 0
    if device.type == 'cuda':
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024**2 # MBに変換

    # ★★★ 実行サマリーを出力 ★★★
    print(f"\n--- 実行サマリー (V5 - EWC) ---")
    print(f"総実行時間: {duration / 60:.2f} 分 ({duration:.2f} 秒)")
    print(f"  うちFIM計算時間: {fim_duration / 60:.2f} 分 ({fim_duration:.2f} 秒)")
    print(f"  純粋な学習時間: {(duration - fim_duration) / 60:.2f} 分 ({(duration - fim_duration):.2f} 秒)")
    print(f"平均学習FPS: {overall_avg_fps:.2f} it/s (バッチ/秒)")
    if device.type == 'cuda':
        print(f"ピークGPUメモリ使用量: {peak_memory_mb:.2f} MB")
    print("---------------------------------")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Deer Re-Identification Retraining Script (V5 - EWC)')
    
    # EWC実行専用なので --strategy 引数は不要
    
    parser.add_argument('--load_version', type=int, default=None,
                        help='Specify a model version number to load from archive (e.g., 3 for v3). Defaults to loading model_final.pth.')
    parser.add_argument('--force_retrain', action='store_true',
                        help='Force retraining even if no new individuals are found.')
    args = parser.parse_args()
    main(args)