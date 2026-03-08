# ファイル名: /app/retraining/run_increment_Distillation.py

import os
import sys
import shutil
import glob
import time
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import torch
import copy
import random

# ==============================================================================
# 1. Config設定
# ==============================================================================
import config
print("🔧 Setting up Experiment Config (RKD + Exemplar Version)...")
config.BATCH_SIZE = 8
config.NUM_EPOCHS = 500
config.NUM_WORKERS = 2

# ==============================================================================
# 2. モジュール読み込み
# ==============================================================================
import database 
from dataset import RetrainingTripletDataset, get_transforms
from model import load_or_initialize_model

# ★ 変更: trainer_Distillation から読み込む
try:
    from trainer_Distillation import run_training_distillation
except ImportError:
    print("⚠️ Warning: 'run_training_distillation' not found in trainer_Distillation.py.")
    sys.exit(1)

from evaluator import (
    build_gallery, 
    evaluate_accuracy_detailed, 
    save_confusion_matrix, 
    visualize_features_tsne
)

# ==============================================================================
# 3. 実験パラメータ
# ==============================================================================
EXPERIMENT_ROOT = "RKD_Increment"
if not os.path.exists(EXPERIMENT_ROOT):
    os.makedirs(EXPERIMENT_ROOT)

BASE_MODEL_PATH = "model_archive/model_v3.pth"
NUM_TRIALS = 5
MAX_STEPS = 20

# ★ 追加: 蒸留損失の重み (通常 1.0 または 0.5~2.0 で調整)
DISTILLATION_LAMBDA = 1.0 

ACCURACY_CSV = os.path.join(EXPERIMENT_ROOT, "final_experiment_results_RKD.csv")
PERFORMANCE_CSV = os.path.join(EXPERIMENT_ROOT, "experiment_performance_log_RKD.csv")
DEFAULT_GENERATED_MODEL_PATH = os.path.join("model_archive", "model_v999.pth")

# ==============================================================================
# ヘルパー関数
# ==============================================================================

def detect_part(file_path):
    """ファイルパスから部位を簡易判定する"""
    path_str = file_path.lower()
    if "face" in path_str: return "face"
    if "fullbody" in path_str: return "fullbody"
    if "body" in path_str: return "body"
    return "unknown"

def print_db_statistics():
    """DB内の全個体の画像枚数を部位ごとに集計して表示する"""
    conn = database.get_db_connection()
    cursor = conn.cursor()
    
    print("\n" + "="*40)
    print(" 📊 DB Image Statistics (Pre-Experiment Check)")
    print("="*40)

    cursor.execute("SELECT id, name FROM individuals ORDER BY id")
    individuals = cursor.fetchall()

    for ind_id, name in individuals:
        cursor.execute("SELECT file_path FROM images WHERE individual_id = %s", (ind_id,))
        paths = [row[0] for row in cursor.fetchall()]
        
        counts = {"face": 0, "body": 0, "fullbody": 0, "unknown": 0}
        for p in paths:
            part = detect_part(p)
            if part in counts: counts[part] += 1
            else: counts["unknown"] += 1
        
        print(f"--- {name} ---")
        print(f"  fullbody  : {counts['fullbody']}枚")
        print(f"  face      : {counts['face']}枚")
        print(f"  body      : {counts['body']}枚")
    
    print("-" * 40 + "\n")
    conn.close()

def get_data_for_rkd_experiment(step_num):
    """
    【RKD + Exemplar 戦略】
    - 現在のステップ: 全画像
    - 過去のステップ: 
        1. 代表画像 (全て)
        2. その他画像 (FaceとBodyからそれぞれ最大30枚ずつランダム抽出)
    """
    conn = database.get_db_connection()
    cursor = conn.cursor()
    
    results = []
    
    # 1. New Data (Step == step_num) -> 全画像
    cursor.execute("""
        SELECT images.file_path, individuals.name
        FROM images
        JOIN individuals ON images.individual_id = individuals.id
        WHERE individuals.entry_step = %s
    """, (step_num,))
    new_data = cursor.fetchall()
    results.extend(new_data)
    
    # 2. Replay Data (Step < step_num)
    cursor.execute("""
        SELECT id FROM individuals 
        WHERE entry_step < %s AND entry_step != 99
    """, (step_num,))
    past_ids = [row[0] for row in cursor.fetchall()]

    replay_count_rep = 0
    replay_count_face = 0
    replay_count_body = 0

    for pid in past_ids:
        # A. 代表画像
        cursor.execute("""
            SELECT images.file_path, individuals.name
            FROM images
            JOIN individuals ON images.individual_id = individuals.id
            WHERE images.individual_id = %s AND images.is_representative = 1
        """, (pid,))
        rep_imgs = cursor.fetchall()
        results.extend(rep_imgs)
        replay_count_rep += len(rep_imgs)

        # B. その他画像 (ランダム抽出)
        cursor.execute("""
            SELECT images.file_path, individuals.name
            FROM images
            JOIN individuals ON images.individual_id = individuals.id
            WHERE images.individual_id = %s AND images.is_representative = 0
        """, (pid,))
        other_imgs_raw = cursor.fetchall()

        faces = [row for row in other_imgs_raw if detect_part(row[0]) == 'face']
        bodies = [row for row in other_imgs_raw if detect_part(row[0]) == 'body'] # fullbody含むなら調整
        
        sample_face = random.sample(faces, min(len(faces), 10))
        sample_body = random.sample(bodies, min(len(bodies), 10))
        
        results.extend(sample_face)
        results.extend(sample_body)
        
        replay_count_face += len(sample_face)
        replay_count_body += len(sample_body)

    conn.close()
    
    total_imgs = len(results)
    print(f"    - New Data (Step {step_num}): {len(new_data)} images")
    print(f"    - Replay Data (Step < {step_num}):")
    print(f"        Representative : {replay_count_rep}")
    print(f"        Random Face    : {replay_count_face}")
    print(f"        Random Body    : {replay_count_body}")
    print(f"🖼️  Total Training Images: {total_imgs}")
    
    return results

def get_step0_ids():
    conn = database.get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM individuals WHERE entry_step = 0")
    ids = [row[0] for row in cursor.fetchall()]
    conn.close()
    return ids

def save_loss_curve_for_experiment(loss_history, save_dir, step_num):
    if not loss_history: return
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker='o')
    plt.title(f"Training Loss (RKD) - Step {step_num}")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(True)
    filename = os.path.join(save_dir, f"loss_curve_step{step_num}.png")
    plt.savefig(filename); plt.close()

def move_generated_files(src_version_str, dest_dir):
    src_dir = os.path.join(config.RESULT_DIR, f"{config.MODEL_VERSION_PREFIX}{src_version_str}")
    if not os.path.exists(src_dir): return
    for file_path in glob.glob(os.path.join(src_dir, "*.png")):
        shutil.move(file_path, os.path.join(dest_dir, os.path.basename(file_path)))
    try: os.rmdir(src_dir)
    except: pass

def evaluate_and_visualize(model, device, step_save_dir, trial_num, current_step):
    step0_ids = get_step0_ids()
    if not step0_ids: return {}
    print(f"    [Eval] Evaluating strict retention on Initial Group (IDs: {step0_ids})...")
    gallery_features, gallery_labels = build_gallery(model, device, step0_ids)
    if gallery_features is None: return {}
    temp_version_name = f"RKD_T{trial_num}_S{current_step}"
    eval_results, confusion_matrices = evaluate_accuracy_detailed(model, device, gallery_features, gallery_labels, step0_ids)
    save_confusion_matrix(confusion_matrices, gallery_labels, temp_version_name, ["RKD_Exp"])
    visualize_features_tsne(model, device, step0_ids, temp_version_name, ["RKD_Exp"])
    move_generated_files(temp_version_name, step_save_dir)
    return eval_results

def append_results_to_list(all_results_list, eval_results, trial, step):
    if not eval_results: return
    for key, data in eval_results.items():
        if key.startswith('all_'):
            all_results_list.append({
                "trial": trial, "step": step, "metric": key,
                "accuracy": f"{data.get('accuracy', 0.0):.4f}",
                "rank5_accuracy": f"{data.get('rank5', 0.0):.4f}",
                "mAP": f"{data.get('mAP', 0.0):.4f}",
                "correct": data.get('correct', 0), "total": data.get('total', 0)
            })

# ==============================================================================
# メイン実験ループ
# ==============================================================================
def run_experiment():
    print("\n" + "="*60)
    print(" 🚀 Distillation (RKD + Exemplar) Strategy - Incremental Experiment")
    print(f"    Target: Retention of Initial Group (Step 0)")
    print(f"    Output Directory: {EXPERIMENT_ROOT}")
    print(f"    Lambda: {DISTILLATION_LAMBDA}")
    print(f"    Trials: {NUM_TRIALS}, Steps: {MAX_STEPS}")
    print("="*60)
    
    print_db_statistics()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    all_results = []
    perf_results = []

    for trial in range(1, NUM_TRIALS + 1):
        trial_str = f"{trial:02d}"
        trial_result_dir = os.path.join(EXPERIMENT_ROOT, f"result_rkd{trial_str}")
        trial_model_dir = os.path.join(EXPERIMENT_ROOT, f"model_archive_rkd{trial_str}")
        
        os.makedirs(trial_result_dir, exist_ok=True)
        os.makedirs(trial_model_dir, exist_ok=True)

        print(f"\n\n=== Trial {trial}/{NUM_TRIALS} Start ===")

        if not os.path.exists(BASE_MODEL_PATH):
            print(f"❌ Error: Base model not found at {BASE_MODEL_PATH}")
            return

        current_model = load_or_initialize_model(BASE_MODEL_PATH, device, config.FEATURE_DIM)
        
        # --- Step 0 Evaluation ---
        print("\n--- Step 0 (Base Model) Evaluation ---")
        step0_dir = os.path.join(trial_result_dir, "v0")
        os.makedirs(step0_dir, exist_ok=True)
        eval_results0 = evaluate_and_visualize(current_model, device, step0_dir, trial, 0)
        append_results_to_list(all_results, eval_results0, trial, 0)
        perf_results.append({"trial": trial, "step": 0, "duration_sec": 0, "avg_fps": 0})
        pd.DataFrame(all_results).to_csv(ACCURACY_CSV, index=False)
        pd.DataFrame(perf_results).to_csv(PERFORMANCE_CSV, index=False)

        # --- Step 1 ～ 7 Training ---
        for step in range(1, MAX_STEPS + 1):
            print(f"\n--- Trial {trial}: Step {step} Training (RKD) ---")
            
            step_dir = os.path.join(trial_result_dir, f"v{step}")
            os.makedirs(step_dir, exist_ok=True)

            image_paths = get_data_for_rkd_experiment(step)
            
            if len(image_paths) < config.BATCH_SIZE:
                print("   ⚠️ Warning: Not enough data. Skipping.")
                continue

            train_dataset = RetrainingTripletDataset(image_paths, transform=get_transforms(is_train=True))
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
                num_workers=config.NUM_WORKERS, drop_last=False
            )

            # Teacherモデル準備
            teacher_model = copy.deepcopy(current_model)
            teacher_model.eval()
            for param in teacher_model.parameters(): param.requires_grad = False
            
            # 学習実行 (RKD)
            start_time = time.time()
            loss_history, avg_fps = run_training_distillation(
                model=current_model, 
                teacher_model=teacher_model,
                dataloader=train_loader, 
                num_epochs=config.NUM_EPOCHS,
                learning_rate=config.LEARNING_RATE, 
                margin=config.TRIPLET_MARGIN,
                device=device, 
                save_path="IGNORED",
                distillation_lambda=DISTILLATION_LAMBDA, # ★ ここを追加
                model_version=999 
            )
            end_time = time.time()
            
            perf_results.append({
                "trial": trial, "step": step, 
                "duration_sec": round(end_time - start_time, 2), "avg_fps": round(avg_fps, 2)
            })
            save_loss_curve_for_experiment(loss_history, step_dir, step)

            # モデル移動
            final_model_name = f"model_v{step}.pth"
            dest_path = os.path.join(trial_model_dir, final_model_name)
            if os.path.exists(DEFAULT_GENERATED_MODEL_PATH):
                shutil.move(DEFAULT_GENERATED_MODEL_PATH, dest_path)
            else:
                print(f"   ❌ Critical Error: Generated model not found at {DEFAULT_GENERATED_MODEL_PATH}")
                return 
            
            current_model = load_or_initialize_model(dest_path, device, config.FEATURE_DIM)

            # 評価
            eval_results = evaluate_and_visualize(current_model, device, step_dir, trial, step)
            append_results_to_list(all_results, eval_results, trial, step)
            pd.DataFrame(all_results).to_csv(ACCURACY_CSV, index=False)
            pd.DataFrame(perf_results).to_csv(PERFORMANCE_CSV, index=False)

        # お掃除
        print(f"\n🧹 Cleaning up model files for Trial {trial}...")
        pth_files = glob.glob(os.path.join(trial_model_dir, "*.pth"))
        for pth in pth_files:
            try: os.remove(pth)
            except: pass
        print("✨ Cleanup complete.")

    print("\n" + "="*60)
    print(f" 🎉 RKD Experiments Completed.")
    print(f" 📄 Accuracy Results: {ACCURACY_CSV}")
    print("="*60)

if __name__ == "__main__":
    run_experiment()