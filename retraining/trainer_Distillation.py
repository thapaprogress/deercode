#retraining/trainer_Distillation.py


import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import torch.nn.functional as F
from model import save_model
import time
import numpy as np

# ==========================================
# 1. 共通ヘルパー関数 (EWCファイルから移植)
# ==========================================

def triplet_loss_hard_mining(hard_ap_distances, hard_an_distances, margin):
    """Hard Tripletの距離の二乗から損失を計算する"""
    loss = F.relu(hard_ap_distances - hard_an_distances + margin)
    non_zero_loss = loss[loss > 0]
    return non_zero_loss.mean() if non_zero_loss.numel() > 0 else torch.tensor(0.0, device=loss.device)

def get_hard_triplets(embeddings, labels, margin):
    """バッチ内でのオンライン・ハードネガティブマイニングを実行"""
    distances = torch.cdist(embeddings, embeddings, p=2) ** 2
    
    batch_size = embeddings.size(0)
    hard_ap = [] 
    hard_an = [] 

    for anchor_idx in range(batch_size):
        anchor_label = labels[anchor_idx]
        positive_indices = (labels == anchor_label).nonzero(as_tuple=True)[0]
        positive_indices = positive_indices[positive_indices != anchor_idx] 
        if len(positive_indices) == 0: continue
        d_aps = distances[anchor_idx, positive_indices]
        d_ap_hard, _ = torch.max(d_aps, dim=0) 
        
        negative_indices = (labels != anchor_label).nonzero(as_tuple=True)[0]
        if len(negative_indices) == 0: continue
        d_ans = distances[anchor_idx, negative_indices]
        d_an_hard, _ = torch.min(d_ans, dim=0) 

        if d_ap_hard - d_an_hard + margin > 0:
            hard_ap.append(d_ap_hard)
            hard_an.append(d_an_hard)

    if not hard_ap:
        return torch.tensor(0.0, device=embeddings.device), 0 
        
    hard_ap = torch.stack(hard_ap)
    hard_an = torch.stack(hard_an)
    
    loss = triplet_loss_hard_mining(hard_ap, hard_an, margin)
    return loss, len(hard_ap)

# ==========================================
# 2. V7 (Distillation) 専用ロジック
# ==========================================

def distillation_loss_relation(student_features, teacher_features):
    """
    [関係性蒸留 Loss]
    特徴量そのものではなく、「バッチ内の画像同士の距離行列（関係性）」を真似させる。
    これにより、絶対座標がズレても、相対的な構造（鹿Aと鹿Bの距離感）が維持される。
    """
    # 1. 距離行列の計算 (p=2, NormalizeしてCos類似度にするのもありだが、今回はL2距離)
    d_student = torch.cdist(student_features, student_features, p=2)
    d_teacher = torch.cdist(teacher_features, teacher_features, p=2)
    
    # 2. 距離行列同士の誤差 (MSE)
    # 値が大きくなりすぎないよう、正規化または平均をとる
    loss = F.mse_loss(d_student, d_teacher)
    return loss

def run_training_distillation(model, teacher_model, dataloader, num_epochs, learning_rate, margin, device, save_path, distillation_lambda, model_version):
    """V7学習ループ (Teacher-Student方式)"""
    print(f"\n--- 再学習 (V7 - Distillation) 開始: Lambda={distillation_lambda} ---")
    
    # 準備
    model.to(device)
    model.train() # 生徒は学習する
    
    teacher_model.to(device)
    teacher_model.eval() # 先生は学習しない
    for param in teacher_model.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    loss_history = []
    fps_history = []
    
    start_time = time.time()

    for epoch in range(num_epochs):
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_reid_loss = 0.0
        epoch_dist_loss = 0.0
        processed_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        
        for batch in pbar:
            images, labels_str = batch
            
            # データ整形
            if not isinstance(images, torch.Tensor) or images.shape[0] == 0: continue
            images = images.to(device)
            try:
                labels = torch.tensor([int(l.replace('deer','')) for l in labels_str], device=device)
            except: continue
            
            optimizer.zero_grad()
            
            # --- Forward Pass ---
            
            # A. Student (新モデル)
            student_features = model(images)
            
            # B. Teacher (旧モデル / 勾配なし)
            with torch.no_grad():
                teacher_features = teacher_model(images)
            
            # --- Loss Calculation ---
            
            # 1. Triplet Loss (識別能力) - 既存のヘルパー関数を使用
            reid_loss, num_triplets = get_hard_triplets(student_features, labels, margin)
            
            # 2. Distillation Loss (記憶維持)
            # ここでは「関係性蒸留」を使用
            dist_loss = distillation_loss_relation(student_features, teacher_features)
            
            # 合算 (Lambdaでバランス調整)
            total_loss = reid_loss + (distillation_lambda * dist_loss)
            
            total_loss.backward()
            optimizer.step()
            
            # ログ集計
            epoch_loss += total_loss.item()
            epoch_reid_loss += reid_loss.item()
            epoch_dist_loss += dist_loss.item()
            processed_batches += 1
            
            pbar.set_postfix({
                'Total': epoch_loss/processed_batches, 
                'ReID': epoch_reid_loss/processed_batches, 
                'Dist': epoch_dist_loss/processed_batches
            })

        # エポック終了処理
        epoch_dur = time.time() - epoch_start
        avg_fps = processed_batches / epoch_dur if epoch_dur > 0 else 0
        avg_loss = epoch_loss / processed_batches if processed_batches > 0 else 0
        
        loss_history.append(avg_loss)
        fps_history.append(avg_fps)
        
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f} (ReID={epoch_reid_loss/processed_batches:.4f}, Dist={epoch_dist_loss/processed_batches:.4f}), FPS={avg_fps:.2f}")

    # 保存
    save_model(model, save_path, model_version=model_version)
    
    total_avg_fps = np.mean(fps_history) if fps_history else 0
    return loss_history, total_avg_fps