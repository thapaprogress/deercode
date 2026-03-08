# ファイル名: /app/Main/ATN_model/model.py
# ATNモデル(SimpleCNN)定義、モデル読込のみ
import torch
import torch.nn as nn
import torch.nn.functional as F # ★ functional をインポート ★
import os # ★ os をインポート ★

class SimpleCNN(nn.Module):
    def __init__(self, feature_dim=128): # ★ feature_dim を受け取るように修正 ★
        super().__init__()
        self.feature_dim = feature_dim
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1_input_dim = 64 * 16 * 16
        self.fc1 = nn.Linear(self.fc1_input_dim, 256)
        self.fc2 = nn.Linear(256, self.feature_dim)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) # ★ torch.relu -> F.relu ★
        x = self.pool(F.relu(self.conv2(x))) # ★ torch.relu -> F.relu ★
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x)) # ★ torch.relu -> F.relu ★
        x = self.fc2(x)
        x = F.normalize(x, p=2, dim=1) # ★ torch.nn.functional -> F ★
        return x

def load_model(model_path, feature_dim=128): # ★ feature_dim を受け取るように修正 ★
    """ Mainパイプライン用のモデル読み込み関数 """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(feature_dim=feature_dim).to(device) # ★ feature_dim を渡す ★
    try:
        if os.path.exists(model_path):
             model.load_state_dict(torch.load(model_path, map_location=device))
             print(f"✅ Main用モデルを '{model_path}' から読み込みました。")
        else:
             print(f"⚠️ Main用モデルファイル '{model_path}' が見つかりません。初期状態で使用します。")
    except Exception as e:
         print(f"❌ Main用モデル読み込みエラー: {e}")
    model.eval()
    return model, device