# ファイル名: /app/retraining/model.py
import torch
import os
import sys

# Mainディレクトリへのパスを追加してSimpleCNNをインポート
main_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Main'))
if main_dir not in sys.path:
    sys.path.append(main_dir)
try:
    from ATN_model.model import SimpleCNN # Mainからモデル定義をインポート
except ImportError as e:
    print(f"❌ エラー: Main/ATN_model/model.py から SimpleCNN をインポートできません: {e}")
    # フォールバックとしてここで定義することも可能だが、インポート推奨
    raise # エラーで停止させる

import config # retraining内のconfigをインポート

def load_or_initialize_model(load_path, device, feature_dim):
    """
    再学習用のモデル読み込み関数。
    指定パス(load_path)から読み込む。存在しなければ初期状態で返す。
    """
    model = SimpleCNN(feature_dim=feature_dim).to(device) # feature_dimを渡す
    if os.path.exists(load_path):
        try:
            model.load_state_dict(torch.load(load_path, map_location=device))
            print(f"✅ 再学習ベースモデルを '{load_path}' から読み込みました。")
        except Exception as e:
            print(f"❌ エラー: モデル読み込み中にエラー: {e}. 初期状態から学習します。")
    else:
        print(f"⚠️ モデルファイル '{load_path}' が見つかりません。初期状態から学習します。")
    return model

def save_model(model, save_path, model_version=None):
    """
    モデルの重みを保存する。
    1. save_path (通常 model_final.pth) に上書き保存。
    2. model_version が指定されていれば、アーカイブディレクトリにもバージョン付きで保存。
    """
    # 1. 通常の上書き保存
    try:
        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"✅ 最新モデルを '{save_path}' に上書き保存しました。")
    except Exception as e:
        print(f"❌ エラー: 最新モデルの保存中にエラーが発生しました: {e}")

    # 2. バージョン付きでアーカイブ保存
    if model_version is not None:
        archive_filename = f"model_{config.MODEL_VERSION_PREFIX}{model_version}.pth"
        archive_path = os.path.join(config.MODEL_ARCHIVE_DIR, archive_filename)
        try:
            os.makedirs(config.MODEL_ARCHIVE_DIR, exist_ok=True)
            torch.save(model.state_dict(), archive_path)
            print(f"✅ モデルバージョン {model_version} を '{archive_path}' にアーカイブ保存しました。")
        except Exception as e:
            print(f"❌ エラー: モデルのアーカイブ保存中にエラーが発生しました: {e}")