import torch
import numpy as np
import os
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
import database
from dataset import RetrainingTripletDataset, get_transforms
from model import load_or_initialize_model

def calculate_cluster_metrics(model, device, individual_ids):
    """
    特徴空間上の「凝集度 (Intra)」と「分離度 (Inter)」を計算する
    """
    model.eval()
    transform = get_transforms(is_train=False)
    
    image_paths = database.get_all_original_image_paths(individual_ids)
    if not image_paths:
        return 0, 0, 0

    dataset = RetrainingTripletDataset(image_paths, transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    features_dict = {} 
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Extracting", leave=False):
            images = images.to(device)
            embeddings = model(images).cpu().numpy()
            for i, label in enumerate(labels):
                if label not in features_dict: features_dict[label] = []
                features_dict[label].append(embeddings[i])
    
    # 1. 凝集度 (Intra-class)
    centroids = []
    intra_dists = []

    sorted_keys = sorted(features_dict.keys(), key=lambda x: int(x.replace('deer','')) if x.replace('deer','').isdigit() else 999)
    
    for label in sorted_keys:
        feats = np.array(features_dict[label])
        if len(feats) < 2: continue
        
        centroid = np.mean(feats, axis=0)
        centroids.append(centroid)
        
        dist = np.mean(np.linalg.norm(feats - centroid, axis=1))
        intra_dists.append(dist)
        
    if not centroids: return 0, 0, 0

    avg_intra = np.mean(intra_dists)

    # 2. 分離度 (Inter-class)
    centroids = np.array(centroids)
    num_classes = len(centroids)
    
    if num_classes < 2:
        avg_inter = 0
    else:
        dists = np.linalg.norm(centroids[:, np.newaxis] - centroids, axis=2)
        sum_dist = np.sum(dists)
        avg_inter = sum_dist / (num_classes * (num_classes - 1))

    # 3. Ratio
    ratio = avg_inter / avg_intra if avg_intra > 0 else 0
    
    return avg_intra, avg_inter, ratio

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--versions', nargs='+', type=int, default=[4, 7], help='Versions to compare')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    trained = database.get_trained_individuals()
    all_ids = [ind['id'] for ind in trained] if trained and isinstance(trained[0], dict) else trained
    
    old_ids, new_ids = [], []
    conn = database.get_db_connection()
    cursor = conn.cursor(dictionary=True)
    if all_ids:
        format_strings = ','.join(['%s'] * len(all_ids))
        cursor.execute(f"SELECT id, name FROM individuals WHERE id IN ({format_strings})", tuple(all_ids))
        for row in cursor.fetchall():
            num = int(row['name'].replace('deer', ''))
            if num <= 10: old_ids.append(row['id'])
            else: new_ids.append(row['id'])
    cursor.close(); conn.close()

    print(f"\n===== クラスタリング分析結果 =====")
    print(f"比較対象: Old(1-10)={len(old_ids)}頭, New(11-15)={len(new_ids)}頭")
    print("\n" + "="*85)
    
    # ヘッダーを見やすく整形
    header_fmt = "| {:^8} | {:^6} | {:^16} | {:^16} | {:^16} |"
    row_fmt    = "| {:^8} | {:^6} | {:^16.4f} | {:^16.4f} | {:^16.4f} |"
    
    print(header_fmt.format("Version", "Group", "Intra (凝集)", "Inter (分離)", "Ratio (スコア)"))
    print(header_fmt.format("", "", "(Low is good)", "(High is good)", "(Higher is BEST)"))
    print("="*85)

    for v in args.versions:
        model_path = os.path.join(config.MODEL_ARCHIVE_DIR, f"model_v{v}.pth")
        if not os.path.exists(model_path): continue
            
        model = load_or_initialize_model(model_path, device, config.FEATURE_DIM)
        
        intra_old, inter_old, ratio_old = calculate_cluster_metrics(model, device, old_ids)
        intra_new, inter_new, ratio_new = calculate_cluster_metrics(model, device, new_ids)
        
        # 結果の出力
        print(row_fmt.format(f"V{v}", "Old", intra_old, inter_old, ratio_old))
        print(row_fmt.format("", "New", intra_new, inter_new, ratio_new))
        print("-" * 85) # モデルごとの区切り線

if __name__ == "__main__":
    main()