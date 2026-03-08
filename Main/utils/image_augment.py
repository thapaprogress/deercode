# image_augment.py

import os
import random
from PIL import Image, ImageFilter
from torchvision import transforms
import torchvision.transforms.functional as F

# --- カスタム変換クラス ---

class RandomGaussianBlur:
    """指定された確率で、画像にランダムな強さのガウシアンブラーを適用する"""
    def __init__(self, radius_range=(0.5, 1.5), p=0.5):
        self.radius_range = radius_range
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            radius = random.uniform(*self.radius_range)
            return img.filter(ImageFilter.GaussianBlur(radius))
        return img

class SlightRandomCrop:
    """指定された確率で、画像の一部をわずかに拡大するようにクロップする"""
    def __init__(self, scale=(0.9, 1.0), ratio=(0.9, 1.1), p=0.5):
        # このsizeはダミー。実際には元の画像のサイズに合わせる
        self.crop = transforms.RandomResizedCrop(size=(64, 64), scale=scale, ratio=ratio)
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            original_size = img.size
            cropped_img = self.crop(img)
            # クロップ後に必ず元のサイズに戻す
            return F.resize(cropped_img, original_size)
        return img

class RandomCutout:
    """画像内にランダムな黒い四角形を配置（Cutout）する"""
    def __init__(self, mask_size_range=(20, 40), n_holes_range=(5, 15)):
        self.mask_size_range = mask_size_range
        self.n_holes_range = n_holes_range

    def __call__(self, img):
        # 確率pを撤廃し、常に実行するように変更
        img_copy = img.copy()
        w, h = img_copy.size
        n_holes = random.randint(*self.n_holes_range)

        for _ in range(n_holes):
            mask_size = random.randint(*self.mask_size_range)
            x_center = random.randint(0, w)
            y_center = random.randint(0, h)
            x1 = int(max(0, x_center - mask_size / 2))
            y1 = int(max(0, y_center - mask_size / 2))
            x2 = int(min(w, x_center + mask_size / 2))
            y2 = int(min(h, y_center + mask_size / 2))
            
            for i in range(x1, x2):
                for j in range(y1, y2):
                    img_copy.putpixel((i, j), (0, 0, 0))
                    
        return img_copy

class SimulateNight:
    """画像全体を暗くし、コントラストを下げて夜間のように見せる"""
    def __init__(self, brightness_factor_range=(0.2, 0.4), contrast_factor_range=(0.4, 0.6)):
        self.brightness_factor_range = brightness_factor_range
        self.contrast_factor_range = contrast_factor_range

    def __call__(self, img):
        # ランダムな輝度とコントラストを決定
        brightness = random.uniform(*self.brightness_factor_range)
        contrast = random.uniform(*self.contrast_factor_range)

        # 輝度とコントラストを調整して夜間のような画像を作成
        img_night = F.adjust_brightness(img, brightness_factor=brightness)
        img_night = F.adjust_contrast(img_night, contrast_factor=contrast)

        return img_night

# --- データ拡張のバリエーション定義 ---
def get_standard_augmentation_list():
    """Cutoutを除いた、標準的なデータ拡張のリストを返す"""
    return [
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, hue=0.05),
        transforms.Compose([
            transforms.RandomRotation(degrees=10),
            transforms.RandomHorizontalFlip(p=1.0),
        ]),
        transforms.Compose([
            transforms.ColorJitter(brightness=0.2),
            RandomGaussianBlur(p=1.0),
        ]),
        SlightRandomCrop(p=1.0),
        SimulateNight(),
    ]

# --- データ拡張の適用と保存 (全画像に対して水増し処理とDB保存を行っていた旧処理）---
# def apply_augmentations(img, output_dir, base_name, count=11):
#     """
#     標準的な水増しを1回ずつ行い、残りの枚数はすべてCutoutを適用する。
#     """
#     standard_augs = get_standard_augmentation_list()
#     cutout_transform = RandomCutout()
    
#     saved_count = 0
#     augmented_paths = [] #保存パスを記録するリストを初期化

#     # 1. 標準的な水増しをリストの順番に1回ずつ適用
#     print("--- 標準的な水増しを実行 ---")
#     for i, transform in enumerate(standard_augs):
#         if saved_count >= count:
#             break # 指定枚数に達したら終了
        
#         aug_img = transform(img)
#         save_path = os.path.join(output_dir, f"{base_name}_aug{i+1}.png")
#         aug_img.save(save_path)
#         print(f"Saved {save_path}")
#         augmented_paths.append(save_path)
#         saved_count += 1

#     # 2. 残りの枚数分、すべてCutoutを適用
#     remaining_count = count - saved_count
#     if remaining_count > 0:
#         print("\n--- Cutoutの水増しを実行 ---")
#         for i in range(remaining_count):
#             aug_img = cutout_transform(img)
#             save_path = os.path.join(output_dir, f"{base_name}_cutout{i+1}.png")
#             aug_img.save(save_path)
#             print(f"Saved {save_path}")

#             augmented_paths.append(save_path)
    
#     return augmented_paths

def generate_augmentations(img, count=11):
    """
    画像を受け取り、水増し処理を適用したPIL Imageオブジェクトのリストを返す。
    ファイル保存は行わない。
    """
    standard_augs = get_standard_augmentation_list()
    cutout_transform = RandomCutout()
    
    augmented_images = []
    saved_count = 0

    # 1. 標準的な水増し
    for transform in standard_augs:
        if saved_count >= count: break
        augmented_images.append(transform(img))
        saved_count += 1

    # 2. 残りはCutout
    remaining_count = count - saved_count
    if remaining_count > 0:
        for _ in range(remaining_count):
            augmented_images.append(cutout_transform(img))
            
    return augmented_images

def save_test_augmentations(img, output_dir, base_name):
    """
    テスト用に、水増し画像を生成して指定されたディレクトリに保存する。
    """
    print(f"--- テスト用の水増し画像を '{output_dir}' に保存します ---")
    os.makedirs(output_dir, exist_ok=True)
    
    augmented_images = generate_augmentations(img) # 上の関数を呼び出す
    
    saved_paths = []
    for i, aug_img in enumerate(augmented_images):
        save_path = os.path.join(output_dir, f"{base_name}_aug{i+1}.png")
        aug_img.save(save_path)
        saved_paths.append(save_path)
        
    print(f"✅ {len(saved_paths)} 枚のテスト画像を保存しました。")

