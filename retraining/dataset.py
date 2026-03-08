# ファイル名: /app/retraining/dataset.py

import os
import random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import warnings

class RetrainingTripletDataset(Dataset):
    def __init__(self, image_paths_with_labels, transform=None):
        """
        Args:
            image_paths_with_labels (list): (image_path, label)のタプルのリスト
            transform (callable, optional): 画像に適用するTransform
        """
        print("Initializing RetrainingTripletDataset...")
        self.image_paths_with_labels = image_paths_with_labels
        self.transform = transform
        
        self.label_to_paths = {}
        for path, label in self.image_paths_with_labels:
            if label not in self.label_to_paths: self.label_to_paths[label] = []
            self.label_to_paths[label].append(path)
            
        self.labels = list(self.label_to_paths.keys())
        
        if len(self.labels) < 2:
            warnings.warn(f"データセットに含まれるクラス数が {len(self.labels)} です。Triplet Lossの学習には最低2クラス必要です。", UserWarning)
            
        print(f"✅ Dataset initialized with {len(self.image_paths_with_labels)} images across {len(self.labels)} classes.")

    def __len__(self):
        return len(self.image_paths_with_labels)

    # def __getitem__(self, index):
    #     anchor_path, anchor_label = self.image_paths_with_labels[index]

    #     positive_list = self.label_to_paths[anchor_label]
    #     positive_path = anchor_path
    #     if len(positive_list) > 1:
    #         while positive_path == anchor_path: positive_path = random.choice(positive_list)

    #     negative_label = anchor_label
    #     available_negative_labels = [l for l in self.labels if l != anchor_label]
    #     if available_negative_labels: negative_label = random.choice(available_negative_labels)
        
    #     negative_list = self.label_to_paths[negative_label]
    #     if not negative_list: # 念のためネガティブ候補がない場合のフォールバック
    #          negative_path = positive_path # 本来ありえないが、エラー回避
    #     else:
    #          negative_path = random.choice(negative_list)

    #     try:
    #         # PngImagePlugin PLTE -> LA エラー対策で convert('RGB') を追加
    #         anchor_img = Image.open(anchor_path).convert("RGB")
    #         positive_img = Image.open(positive_path).convert("RGB")
    #         negative_img = Image.open(negative_path).convert("RGB")
    #     except FileNotFoundError as e:
    #         warnings.warn(f"画像ファイルが見つかりません: {e}. ダミー画像を返します。", UserWarning)
    #         dummy_img = Image.new('RGB', (64, 64), color = 'black'); anchor_img, positive_img, negative_img = dummy_img, dummy_img, dummy_img
    #     except Exception as e:
    #          warnings.warn(f"画像読み込み中に予期せぬエラー: {e}. ダミー画像を返します。", UserWarning)
    #          dummy_img = Image.new('RGB', (64, 64), color = 'black'); anchor_img, positive_img, negative_img = dummy_img, dummy_img, dummy_img

    #     if self.transform:
    #         anchor_img = self.transform(anchor_img)
    #         positive_img = self.transform(positive_img)
    #         negative_img = self.transform(negative_img)

    #     return anchor_img, positive_img, negative_img, anchor_label, anchor_label, negative_label
    def __getitem__(self, index):
        # *** 修正点1: Anchor画像とラベルのみを返すように簡素化 ***
        anchor_path, anchor_label = self.image_paths_with_labels[index]

        try:
            anchor_img = Image.open(anchor_path).convert("RGB")
        except FileNotFoundError as e:
            warnings.warn(f"画像ファイルが見つかりません: {e}. ダミー画像を返します。", UserWarning)
            dummy_img = Image.new('RGB', (64, 64), color = 'black'); anchor_img = dummy_img
        except Exception as e:
            warnings.warn(f"画像読み込み中に予期せぬエラー: {e}. ダミー画像を返します。", UserWarning)
            dummy_img = Image.new('RGB', (64, 64), color = 'black'); anchor_img = dummy_img

        if self.transform:
            anchor_img = self.transform(anchor_img)
            
        # *** 修正点2: 返す要素を (画像, ラベル) のみとする ***
        # trainer.pyでTripletの構築とマイニングを行う
        return anchor_img, anchor_label # 新しい返り値

def get_transforms(is_train=True):
    """学習用・評価用に応じたTransformを取得"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.05),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])