# 設定ファイル (学習率、パス、DB設定再利用など)
# ファイル名: /app/retraining/config.py

import sys
import os

# Mainディレクトリへのパスを追加
main_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Main'))
if main_dir not in sys.path:
    sys.path.append(main_dir)

try:
    from db_config import DB_CONFIG # MainのDB設定をインポート
except ImportError:
    print("❌ エラー: Main/db_config.pyが見つかりません。")
    DB_CONFIG = {
    "host": "host.docker.internal",
    "user": "root",
    "password": "",  # ← ここを空にする！
    "database": "deer_identification_db",
    "port": 3306
    }

# --- 再学習用の設定 (絶対パスを動的に取得) ---
config_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(config_dir, '..'))

MODEL_LOAD_PATH = os.path.join(project_root, "Main", "ATN_model", "model_final.pth")
MODEL_SAVE_PATH = os.path.join(project_root, "Main", "ATN_model", "model_final.pth")
MODEL_ARCHIVE_DIR = os.path.join(config_dir, "model_archive") # 過去バージョン保存先

# 学習ハイパーパラメータ
LEARNING_RATE = 0.0001
BATCH_SIZE = 8
NUM_EPOCHS = 10 # テスト用に減らす (本番なら 100-500)
TRIPLET_MARGIN = 0.5

# データに関する設定
MAX_REPRESENTATIVE_IMAGES = 50 # 旧個体の代表fullbody枚数
OLD_PART_SAMPLE_COUNT = 30   # 旧個体のface/bodyのサンプリング枚数
NUM_WORKERS = 0

# 結果保存用
RESULT_DIR = os.path.join(config_dir, "result")
MODEL_VERSION_PREFIX = "v" # モデルバージョンの接頭辞 (例: v1, v2)

# 特徴量ベクトルの次元数 (モデルに合わせて変更)
FEATURE_DIM = 128