# ファイル名: /app/retraining/retrain_main.py

import torch,os
from torch.utils.data import DataLoader
from collections import Counter # ログ出力用
import matplotlib.pyplot as plt # グラフ描画用
from datetime import datetime # ファイル名用
import argparse

import config
import database 
from dataset import RetrainingTripletDataset, get_transforms
from model import load_or_initialize_model
from trainer import run_training
from evaluator import build_gallery, evaluate_accuracy_detailed, write_evaluation_csv, save_confusion_matrix, visualize_features_tsne
import time
import numpy as np

def save_loss_curve(loss_history, model_version, new_individual_names):
    """学習曲線グラフを保存 (バージョン別フォルダ)"""
    if not loss_history:
        print("⚠️ 損失履歴がないため、学習曲線グラフの保存をスキップします。")
        return

    # バージョンごとのディレクトリパスを作成
    version_dir = os.path.join(config.RESULT_DIR, f"{config.MODEL_VERSION_PREFIX}{model_version}")
    os.makedirs(version_dir, exist_ok=True) # ディレクトリがなければ作成

    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_names_str = "_".join(sorted(new_individual_names)) if new_individual_names else "init"
    filename = f"loss_curve_{config.MODEL_VERSION_PREFIX}{model_version}_trained_{new_names_str}_{timestamp_file}.png"
    save_path = os.path.join(version_dir, filename) # 保存パスをバージョンディレクトリ内に変更

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker='o', linestyle='-')
    plt.title(f"Training Loss Curve - Model v{model_version} trained {new_names_str}")
    plt.xlabel("Epoch")
    plt.ylabel("Average Triplet Loss")
    plt.grid(True)
    plt.tight_layout()
    try:
        plt.savefig(save_path)
        print(f"✅ 学習曲線グラフを '{save_path}' に保存しました。")
    except Exception as e:
        print(f"❌ 学習曲線保存エラー: {e}")
    plt.close() # メモリ解放

def main(args):
    # ★★★ 処理時間計測開始 ★★★
    start_time = time.time()
    print("===== 再学習プロセスを開始します =====")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Using device: {device}")
    
    # --- モデルバージョンの決定 ---
    current_version = database.get_latest_model_version()
    new_version = current_version + 1
    print(f"現在のモデルバージョン: v{current_version}, 今回学習後のバージョン: v{new_version}")

    # 1. 学習対象の決定
    untrained_individuals = database.get_untrained_individuals(); trained_ids = database.get_trained_individuals()
    if not untrained_individuals and not args.force_retrain: # ★★★ 強制再学習フラグを追加 ★★★
        print("未学習個体なし。スキップします。(強制実行する場合は --force_retrain を使用)"); print("===== 完了 ====="); return
    new_ids = [ind['id'] for ind in untrained_individuals]; new_names = [ind['name'] for ind in untrained_individuals]
    print(f"新規: {new_names} ({new_ids})"); print(f"旧: {trained_ids}")

    # 2. データパスの取得
    try:
        image_paths = database.get_image_paths_for_training(
            new_individual_ids=new_ids,
            old_individual_ids=trained_ids,
            representative_count=config.MAX_REPRESENTATIVE_IMAGES,
            part_sample_count=config.OLD_PART_SAMPLE_COUNT
        )
    except ValueError as e:
        print(e)
        print("===== 再学習プロセスを中断しました =====")
        return

    # --- DB取得枚数ログ ---
    print("\n--- DBから取得した画像枚数 (学習前) ---")
    counts = Counter() # この変数は後で使う
    paths_by_deer = {}
    for path, name in image_paths:
        try: # パスから部位名を取得（エラーハンドリング追加）
            part = os.path.basename(os.path.dirname(path))
            if part not in ['fullbody', 'face', 'body']: # 想定外のパス構造の場合
                 part = 'unknown'
        except Exception:
             part = 'unknown_path_error'
             
        key = (name, part)
        counts[key] += 1
        if name not in paths_by_deer: paths_by_deer[name] = Counter()
        paths_by_deer[name][part] += 1

    # 集計結果を表示 (数値でソート)
    try:
        sorted_keys = sorted(paths_by_deer.keys(), key=lambda x: int(x.replace('deer','')) if x.replace('deer','').isdigit() else float('inf'))
    except Exception as e:
        print(f"DEBUG: 個体リストのソート中にエラー: {e}")
        sorted_keys = list(paths_by_deer.keys())

    for name in sorted_keys:
        print(f"--- {name} ---")
        for part in ['fullbody', 'face', 'body']: # 表示順を固定
            count = paths_by_deer[name].get(part, 0)
            print(f"  {part:<10}: {count}枚")
    print("----------------------------------------")
    # --- DB取得枚数ログ 終了 ---

    # 3. データセットとデータローダー
    train_transforms = get_transforms(is_train=True)
    train_dataset = RetrainingTripletDataset(image_paths, transform=train_transforms)
    if len(train_dataset) == 0:
        print("❌ エラー: 学習データが0件です。処理を中断します。")
        print("===== 再学習プロセスを中断しました =====")
        return
    elif len(train_dataset) < config.BATCH_SIZE * 2:
         print(f"⚠️ 警告: 学習データ数が ({len(train_dataset)}) でバッチサイズ ({config.BATCH_SIZE}) に対して少なすぎます。学習が不安定になる可能性があります。")

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        drop_last=False # データ数が少ない場合でも最後のバッチを使う
    )

    # 4. モデル準備
    # ★★★ コマンドライン引数で読み込むモデルパスを決定 ★★★
    load_path = config.MODEL_LOAD_PATH # デフォルトは最新モデル
    if args.load_version is not None:
        # 特定のバージョンを指定された場合、アーカイブから読み込む
        archive_filename = f"model_{config.MODEL_VERSION_PREFIX}{args.load_version}.pth"
        load_path = os.path.join(config.MODEL_ARCHIVE_DIR, archive_filename)
        print(f"指定されたバージョン v{args.load_version} を '{load_path}' から読み込みます。")
        if not os.path.exists(load_path):
             print(f"❌ エラー: 指定されたモデルバージョンファイルが見つかりません: {load_path}")
             print("===== 中断 ====="); return
    #model = load_or_initialize_model(config.MODEL_LOAD_PATH, device, config.FEATURE_DIM)
    model = load_or_initialize_model(load_path, device, config.FEATURE_DIM)
    
    # ★★★ ここにデバッグ文と中断処理を挿入 ★★★
    # print("\n=======================================================")
    # print("✅ モデルとデータローダーのロード検証完了。トレーニングを中断します。")
    # print(f"   データセット内の総画像数: {len(train_dataset)}")
    # print(f"   データローダー内のバッチ数: {len(train_dataloader)}")
    # print("=======================================================")
    # return
    # ★★★ デバッグ文と中断処理ここまで ★★★

    # ★ GPUメモリ使用量の計測開始
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    # 5. トレーニング実行 (損失履歴を受け取る)
    loss_history, overall_avg_fps = run_training(
        model=model,
        dataloader=train_dataloader,
        num_epochs=config.NUM_EPOCHS,
        learning_rate=config.LEARNING_RATE,
        margin=config.TRIPLET_MARGIN,
        device=device,
        save_path=config.MODEL_SAVE_PATH,
        model_version=new_version
    )

    # --- 再学習完了後 ---
    # 6. 古い特徴量削除 (選択肢1: 保存しない方針)
    # database.delete_all_features() # 特徴量を保存しないので不要

    # 7. モデルバージョン更新 (ファイルで管理)
    current_version = database.get_latest_model_version()
    new_version = current_version + 1
    database.save_new_model_version(new_version)
    print(f"モデルバージョンが v{new_version} に更新されました。")

    # 8. 学習曲線グラフを保存
    save_loss_curve(loss_history, new_version, new_names)

    # 9. 評価実行と結果保存
    all_ids_after_training = trained_ids + new_ids
    gallery_features, gallery_labels = build_gallery(model, device, all_ids_after_training)
    if gallery_features is not None and gallery_labels is not None: # gallery_labelsもチェック
        eval_results, confusion_matrices = evaluate_accuracy_detailed(model, device, gallery_features, gallery_labels, all_ids_after_training)
        if eval_results:
            write_evaluation_csv(eval_results, new_version, new_names)
            # 混同行列グラフを保存 (gallery_labelsがあることを確認)
            save_confusion_matrix(confusion_matrices, gallery_labels, new_version, new_names)
        # t-SNE可視化を実行 (gallery_labelsがあることを確認)
        visualize_features_tsne(model, device, all_ids_after_training, new_version, new_names)
    else:
        print("ギャラリーが構築できなかったため、評価と可視化をスキップします。")


    # 10. 学習済みフラグ更新
    database.mark_individuals_as_trained(new_ids)

    print("===== 再学習プロセスが正常に完了しました =====")

    # ★★★ 処理時間計測終了と表示 ★★★
    end_time = time.time()
    duration = end_time - start_time

    # ★ ピークGPUメモリ使用量の計測終了
    peak_memory_mb = 0
    if device.type == 'cuda':
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024**2 # MBに変換

    # ★★★ 実行サマリーを出力 ★★★
    print(f"\n--- 実行サマリー (V4 - Replay) ---")
    print(f"総実行時間: {duration / 60:.2f} 分 ({duration:.2f} 秒)")
    print(f"平均学習FPS: {overall_avg_fps:.2f} it/s (バッチ/秒)")
    if device.type == 'cuda':
        print(f"ピークGPUメモリ使用量: {peak_memory_mb:.2f} MB")
    print("---------------------------------")
if __name__ == "__main__":
    # ★★★ コマンドライン引数を解析 ★★★
    parser = argparse.ArgumentParser(description='Deer Re-Identification Retraining Script')
    parser.add_argument('--load_version', type=int, default=None,
                        help='Specify a model version number to load from archive (e.g., 3 for v3). Defaults to loading model_final.pth.')
    parser.add_argument('--force_retrain', action='store_true',
                        help='Force retraining even if no new individuals are found.')
    args = parser.parse_args()
    main(args) # 解析結果をmain関数に渡す