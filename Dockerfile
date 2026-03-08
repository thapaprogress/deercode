# ベースイメージ（Debianベースで軽量）
FROM python:3.10-slim

# システムパッケージの更新と必要な依存関係のインストール
# ここに openssh-client を追加しました
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    cmake \
    ninja-build \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

# 作業ディレクトリを設定
WORKDIR /app
RUN pip install --upgrade pip
# COPY requirements.txt .
# pipのアップグレードとrequirementsインストール
# RUN pip install --upgrade pip \
#     && pip install torch torchvision torchaudio \
#     && pip install --no-cache-dir -r requirements.txt
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# 3. その他の依存関係インストール
RUN pip install git+https://github.com/Megvii-BaseDetection/YOLOX.git --no-build-isolation
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# 実行コマンド（必要に応じて変更）
CMD [ "sleep", "infinity" ]
