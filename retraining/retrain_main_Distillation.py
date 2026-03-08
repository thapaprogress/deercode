import torch, os, sys
from torch.utils.data import DataLoader
from collections import Counter
import matplotlib.pyplot as plt
from datetime import datetime
import argparse
import time
import numpy as np

import config
import database 
from dataset import RetrainingTripletDataset, get_transforms
from model import load_or_initialize_model

# ★★★ V7専用のトレーナーをインポート ★★★
try:
    from trainer_Distillation import run_training_distillation
except ImportError:
    print("❌ エラー: trainer_Distillation.py が見つかりません。")
    sys.exit(1)

# グラフ保存関数
def save_loss_curve(loss_history, model_version, new_individual_names):
    if not loss_history: return
    version_dir = os.path.join(config.RESULT_DIR, f"{config.MODEL_VERSION_PREFIX}{model_version}")
    os.makedirs(version_dir, exist_ok=True) 
    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_names_str = "_".join(sorted(new_individual_names)) if new_individual_names else "init"
    filename = f"loss_curve_v{model_version}_Distillation_{timestamp_file}.png"
    save_path = os.path.join(version_dir, filename) 
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker='o', linestyle='-')
    plt.title(f"V7 Distillation Loss - v{model_version}")
    plt.grid(True); plt.tight_layout()
    plt.savefig(save_path); plt.close()

# 評価モジュール
try:
    from evaluator import build_gallery, evaluate_accuracy_detailed, write_evaluation_csv, save_confusion_matrix, visualize_features_tsne
except ImportError:
    print("❌ エラー: evaluator.py が見つかりません。")
    sys.exit(1)

# ★ V7 ハイパーパラメータ (論文推奨値を参考に調整)
# 識別Lossに対する蒸留Lossの重み。
# 1.0 だと「識別」と「記憶」を同等に扱う。
# 崩壊を防ぎたい場合はこれを大きくする (例: 2.0 ~ 5.0)
DISTILLATION_LAMBDA = 2.0 

def main(args):
    start_time = time.time()
    print("===== 再学習プロセス (V7 - Distillation) を開始します =====")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # バージョン管理
    current_version = database.get_latest_model_version()
    new_version = current_version + 1
    print(f"Base Version: v{current_version} -> Target Version: v{new_version}")

    # 1. 学習対象の決定
    # untrained = database.get_untrained_individuals(); trained = database.get_trained_individuals()
    # trained_ids = [ind['id'] for ind in trained]
    # new_ids = [ind['id'] for ind in untrained]
    # 1. 学習対象の決定
    untrained = database.get_untrained_individuals()
    
    # 【修正】trained は既にIDのリストなので、そのまま代入します
    trained_ids = database.get_trained_individuals() 
    
    # untrained は辞書のリストなので、IDを取り出します
    new_ids = [ind['id'] for ind in untrained]

    if not untrained and not args.force_retrain:
        print("未学習個体なし。終了します。"); return

    print(f"新規学習対象: {len(new_ids)}体, 既存知識維持対象: {len(trained_ids)}体")

    # 2. データセット準備 (V4 Replay方式を採用)
    # 論文の手法は「Replay + Distillation」なので、データは混合させます。
    train_transforms = get_transforms(is_train=True)
    
    try:
        # 新旧混合データを取得
        image_paths = database.get_image_paths_for_training(
            new_individual_ids=new_ids,
            old_individual_ids=trained_ids,
            representative_count=config.MAX_REPRESENTATIVE_IMAGES, # Replay用
            part_sample_count=config.OLD_PART_SAMPLE_COUNT
        )
        dataset = RetrainingTripletDataset(image_paths, transform=train_transforms)
        dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
        print(f"学習データ数: {len(dataset)} 枚 (新旧混合)")
    except ValueError as e:
        print(f"❌ データセット作成エラー: {e}"); return

    # 3. モデル準備 (重要: 2つのモデルを用意)
    
    # A. 読み込むモデルのパス決定
    load_path = config.MODEL_LOAD_PATH
    if args.load_version is not None:
        archive_filename = f"model_{config.MODEL_VERSION_PREFIX}{args.load_version}.pth"
        load_path = os.path.join(config.MODEL_ARCHIVE_DIR, archive_filename)
        
    if not os.path.exists(load_path):
        print(f"❌ モデルファイルが見つかりません: {load_path}"); return

    print(f"ロード元モデル: {load_path}")

    # B. Studentモデル (学習する方)
    student_model = load_or_initialize_model(load_path, device, config.FEATURE_DIM)
    
    # C. Teacherモデル (先生役 / Frozen)
    # 全く同じ重みをロードする
    teacher_model = load_or_initialize_model(load_path, device, config.FEATURE_DIM)
    
    # 4. トレーニング実行 (V7)
    loss_history, avg_fps = run_training_distillation(
        model=student_model,
        teacher_model=teacher_model, # 先生を渡す
        dataloader=dataloader,
        num_epochs=config.NUM_EPOCHS,
        learning_rate=config.LEARNING_RATE,
        margin=config.TRIPLET_MARGIN,
        device=device,
        save_path=config.MODEL_SAVE_PATH,
        distillation_lambda=DISTILLATION_LAMBDA,
        model_version=new_version
    )

    # 5. 後処理 (保存・評価)
    database.save_new_model_version(new_version)
    save_loss_curve(loss_history, new_version, [ind['name'] for ind in untrained])
    
    # 評価
    all_ids = trained_ids + new_ids
    gallery_feats, gallery_labels = build_gallery(student_model, device, all_ids)
    if gallery_feats is not None:
        eval_results, cm = evaluate_accuracy_detailed(student_model, device, gallery_feats, gallery_labels, all_ids)
        if eval_results:
            write_evaluation_csv(eval_results, new_version, [ind['name'] for ind in untrained])
            save_confusion_matrix(cm, gallery_labels, new_version, [ind['name'] for ind in untrained])
        visualize_features_tsne(student_model, device, all_ids, new_version, [ind['name'] for ind in untrained])

    database.mark_individuals_as_trained(new_ids)
    
    duration = time.time() - start_time
    print(f"\n--- 実行サマリー (V7 - Distillation) ---")
    print(f"完了: v{new_version}")
    print(f"実行時間: {duration:.2f}秒")
    print("----------------------------------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--load_version', type=int, default=None)
    parser.add_argument('--force_retrain', action='store_true')
    args = parser.parse_args()
    main(args)