import os
import random
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# --------- Siamese Network ---------
class SiameseNet(nn.Module):
    def __init__(self):
        super(SiameseNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # 入力画像112x112 → 畳み込み後サイズを計算してください (簡単計算で53x53)
        self.fc = nn.Sequential(
            #nn.Linear(32 * 53 * 53, 128),
            nn.Linear(32 * 26 * 26, 128), 
            nn.ReLU(),
            nn.Linear(128, 64)
        )
    def forward_once(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
    def forward(self, x1, x2):
        out1 = self.forward_once(x1)
        out2 = self.forward_once(x2)
        return out1, out2

# --------- Contrastive Loss ---------
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
    def forward(self, out1, out2, label):
        dist = torch.nn.functional.pairwise_distance(out1, out2)
        loss = (1 - label) * dist.pow(2) + label * torch.clamp(self.margin - dist, min=0).pow(2)
        return loss.mean()

# --------- Deer Dataset ---------
class SiameseDeerDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.label_to_indices = {}

        # フォルダ名ごとにラベル割り当て
        label_names = sorted(os.listdir(root_dir))
        for label_idx, label_name in enumerate(label_names):
            label_folder = os.path.join(root_dir, label_name)
            if not os.path.isdir(label_folder):
                continue
            img_files = [os.path.join(label_folder, f) for f in os.listdir(label_folder) if f.lower().endswith(('.jpg','.png','.jpeg'))]
            self.image_paths.extend(img_files)
            self.labels.extend([label_idx] * len(img_files))
            self.label_to_indices[label_idx] = list(range(len(self.labels) - len(img_files), len(self.labels)))

    def __getitem__(self, index):
        img1_path = self.image_paths[index]
        label1 = self.labels[index]
        img1 = Image.open(img1_path).convert('RGB')
        if self.transform:
            img1 = self.transform(img1)

        should_get_same = random.randint(0, 1)
        if should_get_same:
            # 同じラベルの他画像から選ぶ
            indices = self.label_to_indices[label1].copy()
            if index in indices:
                indices.remove(index)
            if len(indices) == 0:
                should_get_same = 0  # 同じラベル画像が一枚しかないなら違うラベルを選ぶ
            else:
                img2_index = random.choice(indices)
        if not should_get_same:
            # 違うラベルの画像から選ぶ
            diff_labels = list(set(self.label_to_indices.keys()) - {label1})
            img2_label = random.choice(diff_labels)
            img2_index = random.choice(self.label_to_indices[img2_label])

        img2_path = self.image_paths[img2_index]
        img2 = Image.open(img2_path).convert('RGB')
        if self.transform:
            img2 = self.transform(img2)

        label = torch.tensor(int(label1 != self.labels[img2_index]), dtype=torch.float32)
        return img1, img2, label

    def __len__(self):
        return len(self.image_paths)

# --------- Transform ---------
transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
])

# --------- データセット＆データローダー ---------
root_dir = './data'  # ここを'./data'に設定（deerA, deerBがここにある想定）
dataset = SiameseDeerDataset(root_dir, transform=transform)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

# --------- モデル・損失関数・最適化 ---------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SiameseNet().to(device)
criterion = ContrastiveLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --------- 学習ループ ---------
epochs = 5
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for img1, img2, label in dataloader:
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)
        out1, out2 = model(img1, img2)
        loss = criterion(out1, out2, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# --------- 距離計算 ---------
def euclidean_distance(t1, t2):
    return torch.sqrt(torch.sum((t1 - t2)**2, dim=1))

# --------- 簡単な可視化 ---------
def visualize_sample(dataset, model, num_samples=5):
    model.eval()
    fig, axes = plt.subplots(num_samples, 2, figsize=(6, num_samples*3))
    for i in range(num_samples):
        img1, img2, label = dataset[i]
        with torch.no_grad():
            out1, out2 = model(img1.unsqueeze(0).to(device), img2.unsqueeze(0).to(device))
            dist = euclidean_distance(out1, out2).item()
        axes[i,0].imshow(img1.permute(1,2,0).cpu())
        axes[i,0].set_title("Image 1")
        axes[i,0].axis('off')
        axes[i,1].imshow(img2.permute(1,2,0).cpu())
        axes[i,1].set_title(f"Image 2\nLabel:{int(label.item())}, Dist:{dist:.2f}")
        axes[i,1].axis('off')
    plt.tight_layout()
    plt.savefig("output.png")  # グラフをファイルとして保存
    #plt.show()

visualize_sample(dataset, model)
