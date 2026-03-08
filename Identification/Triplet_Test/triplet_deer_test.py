# import os
# import random
# import torch
# from torch.utils.data import Dataset, DataLoader
# from torchvision import transforms, utils
# from PIL import Image
# import matplotlib.pyplot as plt
# import numpy as np
# import torch.nn as nn
# import torch.nn.functional as F
# import csv
# from triplet_deer_dataset import TripletDeerDataset as AugmentedTripletDeerDataset

# #シンプルなCNN定義--------------------------------------------------------------------------------
# class SimpleCNN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
#         self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
#         self.pool = nn.MaxPool2d(2, 2)
#         self.fc1 = nn.Linear(64 * 16 * 16, 256)
#         self.fc2 = nn.Linear(256, 128)

#     def forward(self, x):
#         x = self.pool(F.relu(self.conv1(x)))
#         x = self.pool(F.relu(self.conv2(x)))
#         x = x.view(x.size(0), -1)
#         x = F.relu(self.fc1(x))
#         x = self.fc2(x)
#         x = F.normalize(x, p=2, dim=1)
#         return x
# #画像表示関数----------------------------------------------------------------------------------
# def imshow_vertical_with_labels(anchor_tensor, positive_tensor, negative_tensor,
#                                  anchor_labels, positive_labels, negative_labels,
#                                  positive_distances, negative_distances, epoch,
#                                  save_path=None):

#     def make_image_row(tensor):
#         img = utils.make_grid(tensor.cpu(), nrow=tensor.size(0), padding=2)
#         return img.numpy().transpose(1, 2, 0)

#     def draw_labels(ax, y_pos, labels, distances, width):
#         for i, (label, dist) in enumerate(zip(labels, distances)):
#             x = i * (64 + 2) + 32
#             ax.text(x, y_pos, f"{label}\n{dist:.3f}", fontsize=10,
#                     color='black', ha='center', va='top', backgroundcolor='white')

#     anchor_img = make_image_row(anchor_tensor)
#     positive_img = make_image_row(positive_tensor)
#     negative_img = make_image_row(negative_tensor)

#     gap_height = 20
#     white_gap = np.ones((gap_height, anchor_img.shape[1], 3), dtype=np.float32)

#     combined_img = np.vstack([anchor_img, white_gap, positive_img, white_gap, negative_img])

#     fig, ax = plt.subplots(figsize=(12, 8))
#     ax.imshow(combined_img)
#     ax.axis('off')

#     anchor_y = 64 + 2 + 2
#     positive_y = anchor_y + 64 + gap_height
#     negative_y = positive_y + 64 + gap_height
#     draw_labels(ax, anchor_y, anchor_labels, [0.0]*len(anchor_labels), anchor_img.shape[1])
#     draw_labels(ax, positive_y, positive_labels, positive_distances, anchor_img.shape[1])
#     draw_labels(ax, negative_y, negative_labels, negative_distances, anchor_img.shape[1])

#     ax.text(-10, 32, "Anchor", va='center', ha='right', fontsize=14, weight='bold', rotation=90)
#     ax.text(-10, 64 + gap_height + 32, "Positive", va='center', ha='right', fontsize=14, weight='bold', rotation=90)
#     ax.text(-10, 64*2 + gap_height*2 + 32, "Negative", va='center', ha='right', fontsize=14, weight='bold', rotation=90)

#     plt.title(f"Epoch {epoch}: Triplet Samples", fontsize=16)
#     plt.tight_layout()
#     if save_path:
#         plt.savefig(save_path)
#     # if epoch == 20:
#     #     plt.show()  # 20のみ表示
#     plt.close()
# #--------------------------------------------------------------------------------------------------------------------------------

# def main():
#     # フォルダ自動生成
#     base_dir = "./Triplet_result"
#     os.makedirs(base_dir, exist_ok=True)
#     existing = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.startswith("result_")]
#     next_num = max([int(d.split("_")[1]) for d in existing if d.split("_")[1].isdigit()] + [0]) + 1
#     save_dir = os.path.join(base_dir, f"result_{next_num}")
#     os.makedirs(save_dir, exist_ok=False)

#     #データローダー初期化
#     transform = transforms.Compose([
#         transforms.Resize((64, 64)),
#         transforms.ToTensor(),
#     ])

#     dataset = AugmentedTripletDeerDataset(root_dir='./data', transform=transform)
#     dataloader = DataLoader(dataset, batch_size=5, shuffle=True)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     #モデルとロス・最適化設定
#     model = SimpleCNN().to(device)
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
#     criterion = nn.TripletMarginLoss(margin=1.0)

#     losses_per_batch = {}
#     total_losses_per_epoch = []

#     #トレーニングループ（20エポック）
#     for epoch in range(20):
#         epoch_loss_sum = 0.0
#         for batch_idx, (anchor, positive, negative,
#                         anchor_labels, positive_labels, negative_labels) in enumerate(dataloader):
#             anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
#             optimizer.zero_grad()
#             anchor_out = model(anchor)
#             positive_out = model(positive)
#             negative_out = model(negative)
#             loss = criterion(anchor_out, positive_out, negative_out)
#             loss.backward()
#             optimizer.step()

#             if batch_idx not in losses_per_batch:
#                 losses_per_batch[batch_idx] = []
#             losses_per_batch[batch_idx].append(loss.item())

#             epoch_loss_sum += loss.item()
            
#             print(f"Epoch {epoch+1} Batch {batch_idx+1} Loss: {loss.item():.4f}")

#              # 指定のエポックでのみ画像保存（10~20 / 10）
#             if (epoch + 1) in [10, 20] and batch_idx == 0:  # 最初のバッチのみ保存
#                 with torch.no_grad():
#                     anchor_out = model(anchor)
#                     positive_out = model(positive)
#                     negative_out = model(negative)
#                     pos_dists = torch.norm(anchor_out - positive_out, dim=1).cpu().numpy()
#                     neg_dists = torch.norm(anchor_out - negative_out, dim=1).cpu().numpy()
                    
#                 sample_path = os.path.join(save_dir, f"Triplet_epoch_{epoch+1}.webp")
#                 imshow_vertical_with_labels(
#                     anchor, positive, negative,
#                     anchor_labels, positive_labels, negative_labels,
#                     pos_dists, neg_dists,
#                     epoch + 1,
#                     save_path=sample_path
#                 ) 
               
#         average_loss = epoch_loss_sum / len(dataloader)
#         total_losses_per_epoch.append(average_loss)
#     torch.save(model.state_dict(), os.path.join(save_dir, "model_final.pth"))
    
#     total_sum_loss = sum(total_losses_per_epoch)
#     loss_csv_path = os.path.join(base_dir, "triplet_losses.csv")
#     file_exists = os.path.exists(loss_csv_path)
#     with open(loss_csv_path, "a") as f:
#         if not file_exists:
#             f.write("result,total_loss\n")
#         f.write(f"{next_num},{total_sum_loss:.4f}\n")
#     # 全体ロスのグラフ（エポックごとの平均ロス）
#     plt.figure(figsize=(10, 6))
#     epochs = range(1, len(total_losses_per_epoch) + 1)
#     plt.plot(epochs, total_losses_per_epoch, marker='o', label='Average Loss per Epoch')
#     plt.title("Triplet Loss per Epoch")
#     plt.xlabel("Epoch")
#     plt.ylabel("Average Loss")
#     plt.legend()
#     plt.grid(True)
#     final_loss_path = os.path.join(save_dir, "Final_Loss.webp")
#     plt.savefig(final_loss_path)
#     # plt.show()
#     plt.close()

#     return next_num, base_dir, save_dir

# def extract_region_label(label):
#     # 例: label = "deerA_normal" → ("deerA", "normal")
#     if "_" not in label:
#         return label, None
#     class_name, region = label.rsplit("_", 1)
#     return class_name, region



# def evaluate_top1_accuracy(model, device, root_dir='./data'):
#         """
#         1. normal画像全体の特徴ベクトルを抽出して保持
#         2. 部位ごとの画像から特徴ベクトルを抽出し、normal特徴ベクトル群と距離比較
#         3. 最短距離のnormal画像のクラスが合っていればcorrect +=1
#         4. 部位ごとに正解数と合計数を記録し、Top-1 Accuracyを計算
#         """
#         from torchvision.datasets import ImageFolder
#         from torchvision import transforms

#         # 全normal画像のパスとラベル収集用
#         normal_images = []
#         normal_labels = []

#         # 部位画像はまとめて regionごとに格納
#         region_images = {'face': [], 'body': [], 'legs': []}
#         region_labels = {'face': [], 'body': [], 'legs': []}

#         # 画像前処理（学習と同じ）
#         transform_eval = transforms.Compose([
#             transforms.Resize((64,64)),
#             transforms.ToTensor(),
#         ])

#         # フォルダ構造をたどって normalとそれ以外で分ける
#         import glob
#         import os

#         # root_dir以下の全画像パス取得
#         all_img_paths = glob.glob(os.path.join(root_dir, '**', '*.jpg'), recursive=True) + \
#                         glob.glob(os.path.join(root_dir, '**', '*.webp'), recursive=True) + \
#                         glob.glob(os.path.join(root_dir, '**', '*.png'), recursive=True)

#         for img_path in all_img_paths:
#             parts = img_path.replace('\\','/').split('/')
#             if len(parts) < 3:
#                 continue
#             filename = os.path.basename(img_path).lower() 
#             cls_part = parts[-2]  # deerAなど
#             region_part = None  

#             if 'normal' in filename:
#                 region_part = 'normal'
#             elif 'face' in filename or 'half_face' in filename:
#                 region_part = 'face'
#             elif 'body' in filename or 'half_body' in filename or 'body_pattern' in filename:
#                 region_part = 'body'
#             elif 'legs' in filename or 'f_legs' in filename or 'b_legs' in filename:
#                 region_part = 'legs'

#             if region_part is None:
#                 continue

#             # フルラベルを仮作成（クラス_部位）
#             full_label = f"{cls_part}_{region_part}"
#             class_name, region = extract_region_label(full_label)

#             if region is None:
#                 continue
#             # 画像読み込み
#             try:
#                 img = Image.open(img_path).convert('RGB')
#             except:
#                 continue
#             img_tensor = transform_eval(img).unsqueeze(0).to(device)

#             if region == 'normal':
#                 normal_images.append(img_tensor)
#                 normal_labels.append(class_name)
#             else:
#                 # 部位評価対象はface, body, legsのみ
#                 if region in ['face', 'body', 'legs']:
#                     region_images[region].append(img_tensor)
#                     region_labels[region].append(class_name)

#         if len(normal_images) == 0:
#             print("⚠️ normal画像が見つかりません。評価できません。")
#             return

#         # normal特徴ベクトルをまとめて計算
#         with torch.no_grad():
#             normal_tensors = torch.cat(normal_images, dim=0)  # [N, C, H, W]
#             normal_features = model(normal_tensors)  # [N, feat_dim]

#         # 部位ごとに正解数・合計数カウント
#         results = {}
#         with torch.no_grad():
#             for region in ['face', 'body', 'legs']:
#                 correct = 0
#                 total = len(region_images[region])
#                 if total == 0:
#                     results[region] = (0,0)
#                     continue
#                 # 部位特徴量をまとめて計算
#                 region_tensors = torch.cat(region_images[region], dim=0)
#                 region_features = model(region_tensors)  # [M, feat_dim]

#                 # 各特徴ベクトルからnormal特徴ベクトルとの距離計算
#                 # dist: [M, N]
#                 dist = torch.cdist(region_features, normal_features)  # コサイン距離でもよいがL2距離

#                 # 最小距離normalのindexを取得
#                 min_indices = torch.argmin(dist, dim=1).cpu().numpy()

#                 # 正解判定
#                 for i, idx in enumerate(min_indices):
#                     pred_class = normal_labels[idx]
#                     true_class = region_labels[region][i]
#                     if pred_class == true_class:
#                         correct += 1
#                 results[region] = (correct, total)

#         return results
    
# def write_eval_csv(base_dir, next_num, results):
#         csv_path = os.path.join(base_dir, "eval_result.csv")
#         file_exists = os.path.exists(csv_path)
#         with open(csv_path, 'a', newline='') as f:
#             writer = csv.writer(f)
#             if not file_exists:
#                 writer.writerow(['result', 'region', 'top1_acc', 'correct', 'total'])
#             for region, (correct, total) in results.items():
#                 acc = correct / total if total > 0 else 0
#                 writer.writerow([next_num, region, f"{acc:.3f}", correct, total])

# if __name__ == "__main__":
#     next_num, base_dir, save_dir = main()

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = SimpleCNN().to(device)

#     # 🔽 追加：学習済みのモデル重みを読み込む
#     model.load_state_dict(torch.load(os.path.join(save_dir, "model_final.pth"), map_location=device))
#     model.eval()

#     # 評価実行（学習後に）
#     results = evaluate_top1_accuracy(model, device, root_dir='./data')

#     if results:
#         base_dir = "./Triplet_result"
#         write_eval_csv(base_dir, next_num, results)
#         print("Top-1 Accuracy evaluation finished. Results:")
#         for region, (correct, total) in results.items():
#             acc = correct / total if total > 0 else 0
#             print(f"{region}: {acc:.3f} ({correct}/{total})")

