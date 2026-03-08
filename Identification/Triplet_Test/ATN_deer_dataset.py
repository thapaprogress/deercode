# ATN_deer_dataset.py

import os
import random
from PIL import Image
from torch.utils.data import Dataset
import re

class TripletDeerDataset(Dataset):
    """
    TripletLoss学習用のハイブリッドデータセット。3つの戦略を組み合わせる。
    1. fullbody vs fullbody (背景耐性)
    2. fullbody vs 部位 (部位関連付け)
    3. 部位 vs 部位 (部位間の一貫性)
    """
    def __init__(self, root_dir, transform=None):
        print("Initializing Advanced Hybrid TripletDeerDataset...")
        self.root_dir = root_dir
        self.transform = transform
        self.part_names = ['body', 'face', 'legs']
        
        # 各クラスの、各部位ごとの画像パスを格納する辞書
        self.class_to_img_paths = {}
        # アンカーとして使える、全画像（fullbody + 部位）のパスとクラスを格納
        self.all_image_paths = [] 

        class_names = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d)) and re.match(r"deer\d+$", d)
        ])

        for class_name in class_names:
            # 各クラスのエントリを初期化
            self.class_to_img_paths[class_name] = {'fullbody': []}
            for part in self.part_names:
                self.class_to_img_paths[class_name][part] = []

            # 全ての画像パスを収集し、カテゴリ分けもしておく
            for folder_name in ['fullbody'] + self.part_names:
                folder_path = os.path.join(root_dir, class_name, folder_name)
                if os.path.isdir(folder_path):
                    for img_name in os.listdir(folder_path):
                        if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                            img_path = os.path.join(folder_path, img_name)
                            # 部位ごとのリストに追加
                            self.class_to_img_paths[class_name][folder_name].append(img_path)
                            # 全画像リストにも追加
                            self.all_image_paths.append((img_path, class_name, folder_name))

        if not self.all_image_paths:
            raise RuntimeError(f"❌ Error: No images found in {root_dir}")
        
        print(f"✅ Found {len(self.all_image_paths)} total images in {len(class_names)} classes.")

    def __len__(self):
        # データセットのサイズは、全画像の枚数とする
        return len(self.all_image_paths)

    def __getitem__(self, index):
        # 1. アンカーを選択 (どの画像もアンカーになりうる)
        anchor_path, anchor_class, anchor_part = self.all_image_paths[index]

        # 2. ポジティブとネガティブの選択戦略をランダムに決定
        rand_val = random.random()

        # 戦略を決定するための候補リストを準備
        positive_candidates = []
        negative_candidates = []
        negative_class_list = [c for c in self.class_to_img_paths.keys() if c != anchor_class]
        
        if not negative_class_list: # クラスが1つしかない場合
             # アンカー以外の画像をポジティブ、ネガティブに設定
            positive_candidates = [p for p in self.class_to_img_paths[anchor_class]['fullbody'] if p != anchor_path]
            if not positive_candidates: positive_candidates = [anchor_path] # 画像が1枚しかない場合
            negative_candidates = positive_candidates

        elif rand_val < 0.4: # 40%
            # --- 戦略A: fullbody vs fullbody (背景耐性学習) ---
            anchor_path = random.choice(self.class_to_img_paths[anchor_class]['fullbody'])
            positive_candidates = self.class_to_img_paths[anchor_class]['fullbody']
            negative_class = random.choice(negative_class_list)
            negative_candidates = self.class_to_img_paths[negative_class]['fullbody']

        elif rand_val < 0.8: # 40%
            # --- 戦略B: fullbody vs 部位 (部位関連付け学習) ---
            anchor_path = random.choice(self.class_to_img_paths[anchor_class]['fullbody'])
            part_to_compare = random.choice(self.part_names)
            positive_candidates = self.class_to_img_paths[anchor_class][part_to_compare]
            negative_class = random.choice(negative_class_list)
            negative_candidates = self.class_to_img_paths[negative_class][part_to_compare]
        else: # 20%
            # --- 戦略C: 部位 vs 部位 (部位間の一貫性学習) ---
            part1 = random.choice(self.part_names)
            part2 = random.choice(self.part_names)
            anchor_candidates = self.class_to_img_paths[anchor_class][part1]
            if anchor_candidates: anchor_path = random.choice(anchor_candidates)
            positive_candidates = self.class_to_img_paths[anchor_class][part2]
            negative_class = random.choice(negative_class_list)
            negative_candidates = self.class_to_img_paths[negative_class][part1] # anchorと同じ部位で比較

        # 候補リストからパスを安全に取得するヘルパー関数
        def get_safe_path(candidates, fallback_candidates, is_positive=False):
            # ポジティブかつアンカーと同じパスを避ける
            if is_positive and candidates and len(candidates) > 1 and anchor_path in candidates:
                path = anchor_path
                while path == anchor_path: path = random.choice(candidates)
                return path
            # 通常の選択
            elif candidates:
                return random.choice(candidates)
            # フォールバック
            else:
                return random.choice(fallback_candidates)

        # パスを決定
        positive_path = get_safe_path(positive_candidates, self.class_to_img_paths[anchor_class]['fullbody'], is_positive=True)
        negative_path = get_safe_path(negative_candidates, self.class_to_img_paths[negative_class_list[0] if negative_class_list else anchor_class]['fullbody'])

        # 画像を読み込み
        anchor_img = Image.open(anchor_path).convert("RGB")
        positive_img = Image.open(positive_path).convert("RGB")
        negative_img = Image.open(negative_path).convert("RGB")

        # Transformを適用
        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)

        return anchor_img, positive_img, negative_img, anchor_class, anchor_class, negative_class if negative_class_list else anchor_class
