# ファイル名: /app/retraining/trainer.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm # 進捗バー表示用
import torch.nn.functional as F 

import config # configから設定を読み込む
from model import save_model
import time # ★ 時間計測モジュールをインポート ★
import numpy as np # ★ 平均計算用にインポート ★

# *** ハードマイニング用損失関数（TripletMarginLossを代替） ***
def triplet_loss_hard_mining(hard_ap_distances, hard_an_distances, margin):
    """
    ハードネガティブマイニングで選択されたTripletの距離の二乗から損失を計算する。
    Args:
        hard_ap_distances (Tensor): Anchor-Positive間のHardest距離の二乗リスト
        hard_an_distances (Tensor): Anchor-Negative間のHardest距離の二乗リスト
        margin (float): Triplet Lossのマージン
    """
    # Triplet Lossの定義: max(0, d_ap^2 - d_an^2 + margin)
    loss = F.relu(hard_ap_distances - hard_an_distances + margin)
    
    # 寄与しない（損失が0の）Tripletを無視する（Non-Zero Triplet Loss）
    non_zero_loss = loss[loss > 0]
    
    return non_zero_loss.mean() if non_zero_loss.numel() > 0 else torch.tensor(0.0, device=loss.device)

def get_hard_triplets(embeddings, labels, margin):
    """バッチ内でのオンライン・ハードネガティブマイニングを実行"""
    
    # 1. 全ペア間のユークリッド距離の二乗を計算
    distances = torch.cdist(embeddings, embeddings, p=2) ** 2
    
    batch_size = embeddings.size(0)
    hard_ap = [] # Hard Anchor-Positive 距離の二乗
    hard_an = [] # Hard Anchor-Negative 距離の二乗

    for anchor_idx in range(batch_size):
        anchor_label = labels[anchor_idx]

        # 1. Anchor-Positive 間の Hardest Positive を探す
        positive_indices = (labels == anchor_label).nonzero(as_tuple=True)[0]
        positive_indices = positive_indices[positive_indices != anchor_idx] 
        
        if len(positive_indices) == 0:
            continue

        # Hardest Positive (最も遠いPositive) の距離を見つける
        d_aps = distances[anchor_idx, positive_indices]
        d_ap_hard, _ = torch.max(d_aps, dim=0) 
        
        # 2. Anchor-Negative 間の Hardest Negative を探す
        negative_indices = (labels != anchor_label).nonzero(as_tuple=True)[0]
        
        if len(negative_indices) == 0:
            continue

        # Hardest Negative (最も近いNegative) の距離を見つける
        d_ans = distances[anchor_idx, negative_indices]
        d_an_hard, _ = torch.min(d_ans, dim=0) 

        # 3. Triplet条件をチェック: Hardest Tripletを収集 (non-trivial triplet) 
        if d_ap_hard - d_an_hard + margin > 0:
            hard_ap.append(d_ap_hard)
            hard_an.append(d_an_hard)

    if not hard_ap:
        return torch.tensor(0.0, device=embeddings.device), 0 
        
    hard_ap = torch.stack(hard_ap)
    hard_an = torch.stack(hard_an)
    
    # 損失の計算
    loss = triplet_loss_hard_mining(hard_ap, hard_an, margin)
    num_triplets = len(hard_ap)

    return loss, num_triplets

# *** train_epoch 関数定義（Hard Miningロジック）***
# run_trainingの前に移動
def train_epoch(model, dataloader, margin, optimizer, device):
    """1エポック分の学習を実行 (ハードネガティブマイニング版)"""
    model.train() # モデルを訓練モードに
    epoch_loss_sum = 0.0
    processed_batches = 0 
    # total_hard_triplets = 0 # 未使用

    # ★ エポックの開始時間を記録
    epoch_start_time = time.time()

    pbar = tqdm(dataloader, desc="Training (Hard Mining)", leave=False)
    for batch in pbar:
        # batchは (画像, ラベル) のタプル
        images, labels_str = batch 
        
        if not isinstance(images, torch.Tensor) or images.shape[0] == 0:
             continue 

        images = images.to(device)
        
        # ラベルを文字列から数値に変換（Hard Miningロジックで使用するため）
        try:
             # 例: ['deer1', 'deer1', 'deer2', ...] -> [1, 1, 2, ...]
             labels_np = torch.tensor([int(l.replace('deer','')) for l in labels_str], device=device)
        except:
             # 無効なラベル形式が含まれる場合、バッチをスキップ
             # print(f"⚠️ 無効なラベル形式が含まれるバッチをスキップします: {labels_str}") 
             continue
        labels = labels_np 

        # 勾配をリセット
        optimizer.zero_grad()

        # モデルを通して特徴量を取得
        embeddings = model(images)

        # ハードネガティブマイニングと損失の計算
        loss_mean, num_triplets = get_hard_triplets(embeddings, labels, margin)

        if num_triplets > 0:
            # 逆伝播と最適化
            loss_mean.backward()
            optimizer.step()
            
            epoch_loss_sum += loss_mean.item() 
            processed_batches += 1
            
            # 進捗バーに現在の平均Lossを表示
            pbar.set_postfix(avg_loss=epoch_loss_sum / processed_batches)

    # ★ エポックの終了時間とFPSを計算
    epoch_end_time = time.time()
    epoch_duration = epoch_end_time - epoch_start_time
    # 1秒あたりのバッチ処理数 (it/s)
    avg_fps = processed_batches / epoch_duration if epoch_duration > 0 else 0 
    avg_loss = epoch_loss_sum / processed_batches if processed_batches > 0 else 0.0
    # 全エポックの平均Lossを返す

    return avg_loss, avg_fps

# *** run_training 関数定義 ***
def run_training(model, dataloader, num_epochs, learning_rate, margin, device, save_path, model_version=None):
    """学習ループ全体を実行し、損失履歴を返す (ハードネガティブマイニング版)"""
    print("\n--- モデルの再学習を開始 (Hard Negative Mining) ---")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 損失履歴を保存するリスト
    loss_history = []
    fps_history = [] # ★ FPS履歴を保存するリスト

    for epoch in range(num_epochs):
        # train_epochがここで呼び出される
        avg_loss, avg_fps = train_epoch(model, dataloader, margin, optimizer, device)

        print(f"Epoch [{epoch+1}/{num_epochs}], Average Hard Triplet Loss: {avg_loss:.4f}, Avg FPS: {avg_fps:.2f} it/s")
        loss_history.append(avg_loss)
        if avg_fps > 0: # 0 FPS (エラー時) は平均から除外
            fps_history.append(avg_fps)

    print("--- 学習完了 ---")
    save_model(model, save_path, model_version=model_version) # model_version を渡す
    
    # ★ 全体の平均FPSを計算
    overall_avg_fps = np.mean(fps_history) if fps_history else 0
    
    return loss_history, overall_avg_fps