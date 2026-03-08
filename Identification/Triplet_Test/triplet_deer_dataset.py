# import os
# import random
# from PIL import Image
# from torch.utils.data import Dataset

# class TripletDeerDataset(Dataset):
#     def __init__(self, root_dir, transform=None):
#         self.root_dir = root_dir
#         self.transform = transform

#         self.valid_keywords = ["normal", "aug1", "aug2", "aug3", "aug4"]
#         self.classes = [cls for cls in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, cls))]

#         # 各クラスに対して、validな画像だけ抽出
#         self.class_to_images = {}
#         for cls in self.classes:
#             cls_path = os.path.join(root_dir, cls)
#             valid_images = []
#             for img_name in os.listdir(cls_path):
#                 lower = img_name.lower()
#                 if any(key in lower for key in self.valid_keywords):
#                     valid_images.append(os.path.join(cls_path, img_name))
#             # 画像が2枚以上あるクラスのみ残す（positive選びのため）
#             if len(valid_images) >= 2:
#                 self.class_to_images[cls] = valid_images

#         # 有効なクラスだけに再フィルタ
#         self.classes = list(self.class_to_images.keys())

#         # クラスごとの画像数ログ（必要なら表示）
#         # for cls, imgs in self.class_to_images.items():
#         #     print(f"{cls}: {len(imgs)} 枚")

#     def __len__(self):
#         # クラス数 × 画像数 の目安
#         return 50

#     def __getitem__(self, idx):
#         # Anchorクラス選択（全体画像を持つクラスのみ）
#         anchor_class = random.choice(self.classes)
#         anchor_imgs = self.class_to_images[anchor_class]
#         anchor_img_path = random.choice(anchor_imgs)
#         anchor_img = Image.open(anchor_img_path).convert('RGB')

#         # Positive（同じクラスでAnchorとは別の画像）
#         positive_img_path = anchor_img_path
#         while positive_img_path == anchor_img_path:
#             positive_img_path = random.choice(anchor_imgs)
#         positive_img = Image.open(positive_img_path).convert('RGB')

#         # Negative（異なるクラスから画像）
#         negative_class = anchor_class
#         while negative_class == anchor_class:
#             negative_class = random.choice(self.classes)
#         negative_imgs = self.class_to_images[negative_class]
#         negative_img_path = random.choice(negative_imgs)
#         negative_img = Image.open(negative_img_path).convert('RGB')

#         # Transform適用
#         if self.transform:
#             anchor_img = self.transform(anchor_img)
#             positive_img = self.transform(positive_img)
#             negative_img = self.transform(negative_img)

#         # クラス名をラベルとして返す（必要なら整数IDに変換してください）
#         return anchor_img, positive_img, negative_img, anchor_class, anchor_class, negative_class
