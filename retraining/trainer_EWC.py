# ファイル名: /app/retraining/trainer_EWC.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F

import config
from model import save_model # model.py から save_model をインポート
import time # ★ 時間計測モジュールをインポート ★
import numpy as np # ★ 平均計算用にインポート ★

# --- EWCが必要とするヘルパー関数 (V4のtrainer.pyからコピー) ---

def triplet_loss_hard_mining(hard_ap_distances, hard_an_distances, margin):
    """Hard Tripletの距離の二乗から損失を計算する"""
    loss = F.relu(hard_ap_distances - hard_an_distances + margin)
    non_zero_loss = loss[loss > 0]
    return non_zero_loss.mean() if non_zero_loss.numel() > 0 else torch.tensor(0.0, device=loss.device)

def get_hard_triplets(embeddings, labels, margin):
    """バッチ内でのオンライン・ハードネガティブマイニングを実行"""
    distances = torch.cdist(embeddings, embeddings, p=2) ** 2
    
    batch_size = embeddings.size(0)
    hard_ap = [] # Hard Anchor-Positive 距離の二乗
    hard_an = [] # Hard Anchor-Negative 距離の二乗

    for anchor_idx in range(batch_size):
        anchor_label = labels[anchor_idx]

        positive_indices = (labels == anchor_label).nonzero(as_tuple=True)[0]
        positive_indices = positive_indices[positive_indices != anchor_idx] 
        if len(positive_indices) == 0:
            continue
        d_aps = distances[anchor_idx, positive_indices]
        d_ap_hard, _ = torch.max(d_aps, dim=0) 
        
        negative_indices = (labels != anchor_label).nonzero(as_tuple=True)[0]
        if len(negative_indices) == 0:
            continue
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
    num_triplets = len(hard_ap)
    return loss, num_triplets

# -----------------------------------------------------------------
# ★★★ V5 (EWC) 専用の関数群 ★★★
# -----------------------------------------------------------------

def compute_fisher_matrix(model, dataloader, device):
    """
    Fisher情報行列 (FIM) の対角成分を計算する。
    FIMは、各パラメータが過去のタスクにとっていかに重要かを示す。
    """
    print("--- EWC: Fisher情報行列 (FIM) の計算を開始 ---")
    
    fisher_diag = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher_diag[name] = torch.zeros_like(param.data)

    model.eval() # 評価モード
    optimizer = optim.SGD(model.parameters(), lr=1e-5) # FIM計算用のダミーオプティマイザ

    total_samples = 0
    for images, labels_str in tqdm(dataloader, desc="Calculating FIM", leave=False):
        if not isinstance(images, torch.Tensor) or images.shape[0] == 0:
             continue 
        images = images.to(device)
        try:
             labels = torch.tensor([int(l.replace('deer','')) for l in labels_str], device=device)
        except:
             continue
        
        optimizer.zero_grad()
        embeddings = model(images)
        # FIM計算には旧タスクのTriplet Lossを使用
        loss, num_triplets = get_hard_triplets(embeddings, labels, config.TRIPLET_MARGIN) 
        
        if num_triplets > 0:
            loss.backward() 

            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher_diag[name] += param.grad.data.clone() ** 2
            
            total_samples += num_triplets

    if total_samples > 0:
        for name in fisher_diag:
            fisher_diag[name] /= total_samples
            
    print(f"--- EWC: FIMの計算が完了 (Total Samples: {total_samples}) ---")
    return fisher_diag

def ewc_penalty(model, old_params, fisher_diag, ewc_lambda):
    """EWCの罰則項（Loss）を計算する"""
    penalty = 0.0
    for name, param in model.named_parameters():
        if name in fisher_diag and param.requires_grad:
            # Fisher(i) * (param(i) - param_old(i))^2
            diff = (param - old_params[name]) ** 2
            penalty += (fisher_diag[name] * diff).sum()
            
    return ewc_lambda * penalty

def train_epoch_ewc(model, dataloader, margin, optimizer, device, old_params, fisher_diag, ewc_lambda):
    """1エポック分の学習を実行 (EWC版)"""
    model.train() # 訓練モード
    epoch_loss_sum = 0.0
    epoch_task_loss_sum = 0.0
    epoch_ewc_loss_sum = 0.0
    processed_batches = 0 
    # ★ エポックの開始時間を記録
    epoch_start_time = time.time()

    pbar = tqdm(dataloader, desc="Training (EWC)", leave=False)
    for batch in pbar:
        images, labels_str = batch 
        
        if not isinstance(images, torch.Tensor) or images.shape[0] == 0:
             continue 
        images = images.to(device)
        try:
             labels = torch.tensor([int(l.replace('deer','')) for l in labels_str], device=device)
        except:
             continue

        optimizer.zero_grad()

        # 1. 新しいタスクの損失 (Triplet Loss) を計算
        embeddings = model(images)
        task_loss, num_triplets = get_hard_triplets(embeddings, labels, margin)

        if num_triplets > 0:
            # 2. EWCの罰則項（ペナルティ）を計算
            ewc_loss = ewc_penalty(model, old_params, fisher_diag, ewc_lambda)
            
            # 3. 2つの損失を合算
            total_loss = task_loss + ewc_loss
            
            total_loss.backward() # 合算した損失で逆伝播
            optimizer.step()
            
            epoch_loss_sum += total_loss.item()
            epoch_task_loss_sum += task_loss.item()
            epoch_ewc_loss_sum += ewc_loss.item()
            processed_batches += 1
            
            pbar.set_postfix(total_loss=epoch_loss_sum / processed_batches, 
                             task_loss=epoch_task_loss_sum / processed_batches,
                             ewc_loss=epoch_ewc_loss_sum / processed_batches)

    # ★ エポックの終了時間とFPSを計算
    epoch_end_time = time.time()
    epoch_duration = epoch_end_time - epoch_start_time
    avg_fps = processed_batches / epoch_duration if epoch_duration > 0 else 0
    avg_loss = epoch_loss_sum / processed_batches if processed_batches > 0 else 0.0
    
    # ★ 平均Lossと平均FPSを返す
    return avg_loss, avg_fps

def run_training_ewc(model, dataloader_new_task, dataloader_old_task, num_epochs, learning_rate, margin, device, save_path, ewc_lambda, model_version=None):
    """EWC学習ループ全体を実行し、損失履歴を返す"""
    print("\n--- モデルの再学習を開始 (EWC) ---")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 1. V3モデルのパラメータを「重要だったパラメータ」としてコピー
    old_params = {name: param.data.clone() for name, param in model.named_parameters() if param.requires_grad}
    
    # ★ FIM計算時間を計測
    fim_start_time = time.time()
    fisher_diag = compute_fisher_matrix(model, dataloader_old_task, device)
    fim_end_time = time.time()
    fim_duration = fim_end_time - fim_start_time # ★ FIM計算時間

    loss_history = []
    fps_history = [] # ★ FPS履歴

    print(f"--- EWC: 新規タスク (Epochs: {num_epochs}, Lambda: {ewc_lambda}) の学習を開始 ---")
    
    for epoch in range(num_epochs):
        avg_loss, avg_fps = train_epoch_ewc(
            model, 
            dataloader_new_task, 
            margin, 
            optimizer, 
            device, 
            old_params, 
            fisher_diag, 
            ewc_lambda
        )
        
        print(f"Epoch [{epoch+1}/{num_epochs}], Average EWC Total Loss: {avg_loss:.4f}, Avg FPS: {avg_fps:.2f} it/s")
        loss_history.append(avg_loss)
        if avg_fps > 0:
            fps_history.append(avg_fps)

    print("--- 学習完了 ---")
    save_model(model, save_path, model_version=model_version)
    # ★ 全体の平均FPSを計算
    overall_avg_fps = np.mean(fps_history) if fps_history else 0
    
    # ★ 損失履歴, FIM時間, 平均FPSを返す
    return loss_history, fim_duration, overall_avg_fps