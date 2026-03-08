#HardATN_deer_test.py
import os
import sys

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    main_dir = os.path.dirname(script_dir)
    sys.path.append(main_dir)
except NameError:
    sys.path.append(os.path.join(os.getcwd(), 'Main'))

import random
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, utils
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import csv
import torch.nn as nn
import torch.nn.functional as F
import glob

from ATN_deer_dataset import TripletDeerDataset

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, 128)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = F.normalize(x, p=2, dim=1)
        return x

def imshow_vertical_with_labels(anchor_tensor, positive_tensor, negative_tensor,
                                anchor_labels, positive_labels, negative_labels,
                                positive_distances, negative_distances, epoch,
                                save_path=None):
    # (この関数の中身は変更なし)
    def make_image_row(tensor):
        img = utils.make_grid(tensor.cpu(), nrow=tensor.size(0), padding=2)
        return np.clip(img.numpy().transpose(1, 2, 0), 0, 1)
    def draw_labels(ax, y_pos, labels, distances):
        for i, (label, dist) in enumerate(zip(labels, distances)):
            x = i * (64 + 2) + 32
            ax.text(x, y_pos, f"{label}\n{dist:.3f}", fontsize=10, color='black', ha='center', va='top', backgroundcolor='white')
    anchor_img, positive_img, negative_img = map(make_image_row, [anchor_tensor, positive_tensor, negative_tensor])
    gap_height = 20
    white_gap = np.ones((gap_height, anchor_img.shape[1], 3), dtype=np.float32)
    combined_img = np.vstack([anchor_img, white_gap, positive_img, white_gap, negative_img])
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(combined_img)
    ax.axis('off')
    anchor_y, positive_y, negative_y = 66, 150, 234
    draw_labels(ax, anchor_y, anchor_labels, [0.0]*len(anchor_labels))
    draw_labels(ax, positive_y, positive_labels, positive_distances)
    draw_labels(ax, negative_y, negative_labels, negative_distances)
    ax.text(-10, 32, "Anchor", va='center', ha='right', fontsize=14, weight='bold', rotation=90)
    ax.text(-10, 114, "Positive", va='center', ha='right', fontsize=14, weight='bold', rotation=90)
    ax.text(-10, 198, "Negative", va='center', ha='right', fontsize=14, weight='bold', rotation=90)
    plt.title(f"Epoch {epoch}: ATN + HardNegative", fontsize=16)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def main():
    base_dir = "./HardATN_result"
    os.makedirs(base_dir, exist_ok=True)
    existing = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.startswith("result_")]
    next_num = max([int(d.split("_")[1]) for d in existing if d.split("_")[1].isdigit()] + [0]) + 1
    save_dir = os.path.join(base_dir, f"result_{next_num}")
    os.makedirs(save_dir)
    print(f"結果は '{save_dir}' に保存されます。")
    transform_train = transforms.Compose([transforms.Resize((64, 64)), transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1), transforms.RandomRotation(20), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    dataset = TripletDeerDataset(root_dir='/app/Test_Data/deer_data', transform=transform_train)
    dataloader = DataLoader(dataset, batch_size=5, shuffle=True, num_workers=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.TripletMarginLoss(margin=1.0)
    num_epochs = 300
    total_losses_per_epoch = []
    print("\n--- 学習開始 ---")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss_sum = 0.0
        for batch_idx, (anchor, positive, negative, anchor_labels, positive_labels, negative_labels) in enumerate(dataloader):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            anchor_labels, positive_labels, negative_labels = list(anchor_labels), list(positive_labels), list(negative_labels)
            with torch.no_grad():
                anchor_out, neg_out = model(anchor), model(negative)
                dists = torch.cdist(anchor_out, neg_out, p=2)
                hard_neg_indices = []
                for i in range(len(anchor_labels)):
                    mask = torch.tensor([0 if anchor_labels[i] == negative_labels[j] else 1 for j in range(len(negative_labels))])
                    masked_dists = dists[i] + (1 - mask) * 1e6
                    hard_neg_indices.append(torch.argmin(masked_dists).item())
                hard_negative = torch.stack([negative[j] for j in hard_neg_indices]).to(device)
                hard_negative_labels = [negative_labels[j] for j in hard_neg_indices]
            optimizer.zero_grad()
            anchor_out, positive_out, negative_out = model(anchor), model(positive), model(hard_negative)
            loss = criterion(anchor_out, positive_out, negative_out)
            loss.backward()
            optimizer.step()
            epoch_loss_sum += loss.item()
            print(f"Epoch {epoch+1} Batch {batch_idx+1}/{len(dataloader)} Loss: {loss.item():.4f}")
            if (epoch + 1) in [50,100,150,200,250,300] and batch_idx == 0:
                model.eval()
                with torch.no_grad():
                    pos_dists = torch.norm(anchor_out - positive_out, dim=1).cpu().numpy()
                    neg_dists = torch.norm(anchor_out - negative_out, dim=1).cpu().numpy()
                    sample_path = os.path.join(save_dir, f"HardATN_epoch_{epoch+1}.webp")
                    imshow_vertical_with_labels(anchor, positive, hard_negative, anchor_labels, positive_labels, hard_negative_labels, pos_dists, neg_dists, epoch + 1, save_path=sample_path)
                model.train()
        average_loss = epoch_loss_sum / len(dataloader)
        total_losses_per_epoch.append(average_loss)
    print("--- 学習完了 ---")
    model_save_dir = r"/app/Main/ATN_model"
    os.makedirs(model_save_dir, exist_ok=True)
    model_save_path = os.path.join(model_save_dir, "model_final.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"学習済みモデルを保存しました: {model_save_path}")
    plt.figure(figsize=(10,6))
    plt.plot(range(1, num_epochs + 1), total_losses_per_epoch, marker='o')
    plt.title("HardATN_Loss_Transition")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.grid(True)
    final_loss_path = os.path.join(save_dir, "Final_Loss.webp")
    plt.savefig(final_loss_path)
    plt.close()
    print(f"損失グラフを保存しました: {final_loss_path}")
    return next_num, base_dir

def find_gallery_image(folder_path, preferred_suffix='_original_normal.png'):
    """指定されたフォルダから最適なギャラリー画像を1枚探すヘルパー関数"""
    if not os.path.isdir(folder_path): return None
    
    all_files = os.listdir(folder_path)
    # 優先度1: 指定されたsuffixを探す
    for fname in all_files:
        if preferred_suffix in fname:
            return os.path.join(folder_path, fname)
    # 優先度2: '_normal.png' を探す
    for fname in all_files:
        if '_normal.png' in fname:
            return os.path.join(folder_path, fname)
    return None

def evaluate_accuracy(model, device, root_dir):
    """fullbodyと各部位の精度を、個体ごとに評価する統合関数"""
    print("\n--- 総合評価開始 ---")
    model.eval()
    transform_eval = transforms.Compose([transforms.Resize((64,64)), transforms.ToTensor()])
    
    # --- 1. 全個体のギャラリー(正解DB)を作成 ---
    # ギャラリーは常にfullbodyの代表画像とする
    gallery_features, gallery_labels = [], []
    for class_dir in sorted(os.listdir(root_dir)):
        fullbody_path = os.path.join(root_dir, class_dir, 'fullbody')
        gallery_img_path = find_gallery_image(fullbody_path)
        if gallery_img_path:
            try:
                img = Image.open(gallery_img_path).convert('RGB')
                with torch.no_grad(): gallery_features.append(model(transform_eval(img).unsqueeze(0).to(device)))
                gallery_labels.append(class_dir)
            except Exception as e: print(f"⚠️ ギャラリー画像読み込みエラー: {gallery_img_path}, {e}")
    
    if not gallery_features:
        print("⚠️ ギャラリー画像が1枚も見つからないため、評価を中止します。")
        return None
    gallery_features = torch.cat(gallery_features, dim=0)
    print(f"  > ギャラリー作成完了 (計 {len(gallery_features)} 個体)")

    # --- 2. 評価の実行 ---
    all_results = {}
    # 評価対象のフォルダリスト ('fullbody'と各部位)
    evaluation_targets = ['fullbody', 'face', 'body', 'legs']

    for target_folder in evaluation_targets:
        print(f"\n--- {target_folder} の評価 ---")
        # 個体ごとの結果を格納する辞書
        per_class_results = {}
        
        for class_dir in sorted(os.listdir(root_dir)):
            query_path = os.path.join(root_dir, class_dir, target_folder)
            if not os.path.isdir(query_path): continue

            query_images, query_labels = [], []
            gallery_img_name = os.path.basename(find_gallery_image(query_path)) if target_folder == 'fullbody' else None

            for img_name in os.listdir(query_path):
                # fullbody評価時はギャラリー画像自身をクエリから除外
                if target_folder == 'fullbody' and img_name == gallery_img_name:
                    continue
                try:
                    img = Image.open(os.path.join(query_path, img_name)).convert('RGB')
                    query_images.append(transform_eval(img).unsqueeze(0).to(device))
                    query_labels.append(class_dir)
                except Exception as e: print(f"⚠️ クエリ画像読み込みエラー: {img_name}, {e}")

            correct, total = 0, len(query_images)
            if total > 0:
                with torch.no_grad():
                    for i in range(total):
                        query_feature = model(query_images[i])
                        dists = torch.cdist(query_feature, gallery_features)
                        pred_idx = torch.argmin(dists, dim=1).item()
                        if gallery_labels[pred_idx] == query_labels[i]: correct += 1
            
            # 個体ごとの結果を保存
            per_class_results[class_dir] = (correct, total)
        
        # 評価結果を整形してall_resultsに追加
        for class_name, (c, t) in per_class_results.items():
            all_results[f'{class_name}_{target_folder}_accuracy'] = (c, t)
        
        # 部位全体の合計精度も計算
        total_correct = sum(res[0] for res in per_class_results.values())
        total_count = sum(res[1] for res in per_class_results.values())
        all_results[f'all_{target_folder}_accuracy'] = (total_correct, total_count)

    return all_results

def write_eval_csv(base_dir, result_num, all_results):
    """評価結果をCSVに追記する関数"""
    csv_path = os.path.join(base_dir, "eval_result.csv")
    file_exists = os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['result_num', 'metric', 'top1_acc', 'correct', 'total'])
        for metric, (correct, total) in all_results.items():
            acc = correct / total if total > 0 else 0
            writer.writerow([result_num, metric, f"{acc:.4f}", correct, total])

if __name__ == "__main__":
    next_num, base_dir = main()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device)
    model_path = r"/app/Main/ATN_model/model_final.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # ★★★ 新しい統合評価関数を呼び出す ★★★
    results = evaluate_accuracy(model, device, root_dir='/app/Test_Data/deer_data')
    
    if results:
        write_eval_csv(base_dir, next_num, results)
        print("\n--- 総合評価結果 (個体別) ---")
        for metric, (correct, total) in results.items():
            acc = correct / total if total > 0 else 0
            print(f"  {metric:<30}: {acc:.4f} ({correct}/{total})")
        
    print("\n--- 全ての処理が完了しました ---")
