# ファイル名: /app/Main/Restudy_lib.py (最終確定版 Ver.2)

from PIL import Image
from torchvision import transforms
import torch
import numpy as np
import mysql.connector
from db_config import DB_CONFIG

# --- 必要な関数のみをインポート ---
from ATN_model.model import load_model # load_model のみインポート
from utils.part_cropper import PartCropper
from utils.image_augment import save_test_augmentations # テスト用水増し保存関数
import os

# 平均 ± (N_SIGMA * 標準偏差) の範囲内に収まっているか
N_SIGMA_THRESHOLD = 3.0
# 許容する外れ値の割合 (全128次元のうち、何割まで分布外を許すか)
OUTLIER_RATIO_THRESHOLD = 0.20 # 20% (要調整)

def get_untrained_individuals():
    """未学習の個体リストを取得 (IDと名前)"""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT id, name, created_at FROM individuals WHERE is_trained = FALSE ORDER BY created_at DESC")
    untrained_individuals = cursor.fetchall()
    cursor.close()
    conn.close()
    return untrained_individuals

def get_individual_images(individual_id):
    """特定の個体の保管画像パスを取得"""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT file_path, part_type, created_at FROM images WHERE individual_id = %s", (individual_id,))
    images = cursor.fetchall()
    cursor.close()
    conn.close()
    return images

# --- 特徴量抽出関数 ---
def get_feature_vector(image_pil):
    """
    1枚のPIL画像から特徴ベクトルを抽出して返す。(64x64カスタムモデル版)
    """
    if ATN_MODEL is None or DEVICE is None:
        raise Exception("ATNモデルが初期化されていません。")

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    img_tensor = transform(image_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        feature = ATN_MODEL(img_tensor)

    return feature.cpu().numpy().flatten()

def load_all_known_features_gallery():
    """
    DBから学習済みの全既知個体の代表画像パスを取得し、
    最新モデルで特徴量を計算して推論用ギャラリーを構築する。
    """
    if ATN_MODEL is None or DEVICE is None:
        print("⚠️ モデルが初期化されていません。ギャラリー構築をスキップします。")
        return None, None
        
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    #gallery_features = []
    gallery_means = []    # 平均値 (Mean)
    gallery_stds = []     # 標準偏差 (StdDev)
    gallery_labels = []
    
    # 全個体のIDと名前を取得
    cursor.execute("SELECT id, name FROM individuals WHERE is_trained = TRUE ORDER BY id")
    individual_records = cursor.fetchall()
    
    if not individual_records:
        cursor.close(); conn.close()
        return None, None, None
        
    print(f"✅ DBから学習済み個体 {len(individual_records)} 体を検出。ギャラリー構築中...")

    # 各個体の代表画像パスを取得し、平均特徴量を計算
    for record in individual_records:
        ind_id = record['id']
        label = record['name']
        
        # 代表全身画像パスを取得
        cursor.execute("""
            SELECT file_path
            FROM images im
            WHERE im.individual_id = %s AND im.is_representative = TRUE AND im.part_type = 'fullbody'
        """, (ind_id,))
        results = cursor.fetchall()
        
        if not results:
            continue
            
        features_for_this_id = []
        for row in results:
            try:
                img = Image.open(row['file_path']).convert('RGB')
                feature = get_feature_vector(img)
                features_for_this_id.append(feature)
            except Exception as e:
                # print(f"⚠️ ギャラリー構築エラー ({label}): {row['file_path']}, {e}")
                continue

        if features_for_this_id:
            # (K, N) shape, K=画像枚数, N=特徴量次元
            features_stack = np.stack(features_for_this_id, axis=0)
            # 平均値を計算
            avg_feature = np.mean(features_stack, axis=0)
            
            # ★ 標準偏差を計算 (軸0に沿って)
            # 画像が1枚しかない場合は、標準偏差を0（広がりなし）とする
            if features_stack.shape[0] > 1:
                std_feature = np.std(features_stack, axis=0)
            else:
                std_feature = np.zeros_like(avg_feature) # ゼロ配列
            #gallery_features.append(avg_feature)
            gallery_means.append(avg_feature)
            gallery_stds.append(std_feature)
            gallery_labels.append(label)

    cursor.close(); conn.close()
    
    if not gallery_means:
        print("⚠️ ギャラリーの特徴量が見つかりませんでした。")
        return None, None, None
        
    # NumPy配列に変換
    #gallery_features_np = np.stack(gallery_features)
    gallery_means_np = np.stack(gallery_means)
    gallery_stds_np = np.stack(gallery_stds) #
    print(f"✅ ギャラリー構築完了 (計 {len(gallery_labels)} 個体)")
    return gallery_means_np, gallery_labels, gallery_stds_np

def identify_individual(image_pil, gallery_means_np, gallery_labels, gallery_stds_np, threshold):
    """
    1枚の画像を入力とし、ギャラリーと比較して個体を識別する。
    """
    if gallery_means_np is None or gallery_means_np.shape[0] == 0:
        return {"result_label": "unknown", "distance": 999.0, "outliers": -1}
    
    try:
        query_feature = get_feature_vector(image_pil)
        
        # Step 1: 平均とのユークリッド距離を計算し、最も近い個体を見つける
        distances = np.linalg.norm(gallery_means_np - query_feature, axis=1)
        
        min_dist_index = np.argmin(distances)
        min_distance = distances[min_dist_index]
        predicted_label = gallery_labels[min_dist_index]
        # Step 2: 距離閾値の判定 (従来)
        # 最小距離が REID_DISTANCE_THRESHOLD (threshold) 未満か？
        if min_distance < threshold:
            
            # --- ★ Step 3: 分布（標準偏差）のチェック (新規) ★ ---
            
            # 最も近かった個体の平均と標準偏差を取得
            closest_mean = gallery_means_np[min_dist_index]
            closest_std = gallery_stds_np[min_dist_index]
            
            # 各次元の差の絶対値
            diff = np.abs(query_feature - closest_mean)
            
            # 各次元の許容範囲 (N * std)
            tolerance = N_SIGMA_THRESHOLD * closest_std
        
            # 最小許容範囲（tolerance_min）を設定し、ゼロ除算や過敏な判定を防ぐ。
            tolerance_min = 0.05 # (要調整: 最小の広がりを仮定)
            tolerance = np.maximum(tolerance, tolerance_min) # 許容範囲が0.01未満にならないようにする
            
            # 許容範囲を超えた次元の数をカウント
            outlier_dimensions = np.sum(diff > tolerance)
            
            # 判定
            # 許容範囲を超えた次元が、全次元 (128) のうち一定割合以下なら許容
            
            if (outlier_dimensions / len(query_feature)) <= OUTLIER_RATIO_THRESHOLD:
                # 分布の内側と判断
                return {"result_label": predicted_label, "distance": min_distance, "outliers": outlier_dimensions}
            else:
                # 距離は近いが、分布から外れている (外れ値)
                print(f"  > ⚠️ 距離は近い({min_distance:.4f})が、'{predicted_label}'の分布から外れています (外れ値次元: {outlier_dimensions})。")
                return {"result_label": "unknown", "distance": min_distance, "outliers": outlier_dimensions}
            
        else:
            # 距離閾値の時点で 'unknown'
            return {"result_label": "unknown", "distance": min_distance, "outliers": -1}
            
    except Exception as e:
        print(f"⚠️ 個体識別中のエラー: {e}")
        return {"result_label": "unknown", "distance": 999.0, "outliers": -1}

# --- データベース操作関数 ---

def get_db_connection():
    """データベースへの接続を取得する"""
    return mysql.connector.connect(**DB_CONFIG)

def ensure_video_exists_db(cursor, video_name):
    """
    videos テーブルに該当の動画名が存在するか確認し、なければ新規登録する。
    """
    if not video_name:
        return True # video_nameがない場合はスキップ

    try:
        # 1. 存在確認
        cursor.execute("SELECT video_name FROM videos WHERE video_name = %s", (video_name,))
        if cursor.fetchone():
            return True  # 既に存在する場合は成功

        # 2. 存在しない場合は新規登録 (INSERT)
        # タイムスタンプや場所などはNULL許容と仮定 (もしNOT NULLならデフォルト値を設定)
        cursor.execute("INSERT INTO videos (video_name, created_at) VALUES (%s, NOW())", (video_name,))
        print(f"  > DBに新規動画レコード '{video_name}' を登録しました。")
        return True
        
    except Exception as e:
        print(f"❌ DBエラー (ensure_video_exists_db): 動画 '{video_name}' の登録に失敗しました: {e}")
        return False

def create_new_deer_entry_db(cursor):
    """DBに新しい鹿のレコードを作成し、IDと名前を返す"""
    cursor.execute("SELECT name FROM individuals WHERE name LIKE 'deer%' ORDER BY CAST(SUBSTRING(name, 5) AS UNSIGNED) DESC LIMIT 1")
    last_deer = cursor.fetchone()
    if last_deer:
        last_num = int(last_deer['name'].replace('deer', ''))
        new_name = f"deer{last_num + 1}"
    else:
        new_name = "deer1"
    cursor.execute("INSERT INTO individuals (name) VALUES (%s)", (new_name,))
    new_id = cursor.lastrowid
    print(f"  > DBに新規個体 '{new_name}' (ID: {new_id}) を登録しました。")
    return new_id, new_name

def add_image_record_db(cursor, individual_id, file_path, part_type, video_name=None, frame_number=None, is_augmented=False, is_representative=False):
    """画像情報をDBに登録し、挿入された画像のIDを返す"""
    print(f"  -> DB登録試行: part='{part_type}', augmented={is_augmented}, representative={is_representative}, path='{os.path.basename(file_path)}'")

    image_id = None
    try:
        # feature_vectorカラムを除いたSQL文
        sql = """
            INSERT INTO images
            (individual_id, file_path, part_type, source_video, frame_number, is_augmented, is_representative)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        params = (individual_id, file_path, part_type, video_name, frame_number, is_augmented, is_representative)
        cursor.execute(sql, params)
        image_id = cursor.lastrowid
    except Exception as e:
        print(f"❌ DB登録エラー (add_image_record_db): {e}")

    return image_id

def get_representative_features(cursor, individual_id, feature_dim=128): # feature_dim は当面不要かも
    """
    指定された個体IDの、既存の代表画像のファイルパスを取得し、特徴量を計算して返す。
    """
    feature_list = []
    try:
        # DBからはファイルパスのみ取得
        cursor.execute(
            """SELECT file_path
               FROM images
               WHERE individual_id = %s AND is_representative = TRUE AND part_type = 'fullbody'""",
            (individual_id,)
        )
        image_records = cursor.fetchall() # [{'file_path': '...'}, ...]

        print(f"  > DBから既存の代表画像パス {len(image_records)} 件を取得。特徴量を計算します...")
        for record in image_records:
            try:
                # 画像ファイルを開いて特徴量を計算
                img = Image.open(record['file_path']).convert("RGB")
                feature = get_feature_vector(img) # 特徴量計算関数を呼び出す
                feature_list.append(feature)
            except FileNotFoundError:
                 print(f"⚠️ 代表画像ファイルが見つかりません: {record['file_path']}")
            except Exception as e:
                print(f"⚠️ 代表画像の特徴量計算エラー: {e}")
    except Exception as e:
        print(f"❌ 代表画像パス取得SQLエラー (get_representative_features): {e}")

    return feature_list

# --- 部位処理関数 ---

def crop_and_register_parts_db(cursor, image_pil, base_save_dir, new_id, new_name, video_name, frame_number, fullbody_index, is_representative_flag, test_save_root_dir=None, test_aug_saved_flags=None):
    """
    部位を検出し、オリジナル画像のみをDBに登録する。
    各部位の最初の1枚だけは、テスト用に水増し結果を別フォルダに保存する。
    """
    if PART_CROPPER is None: return

    print(f"\n--- 部位の検出とDB登録を開始 ({new_name}) ---")

    part_generator = PART_CROPPER.detect_and_create_part_variants(image_pil)

    for part_info in part_generator:
        part_type = part_info['name']
        part_image = part_info['img']

        part_save_dir = os.path.join(base_save_dir, part_type)
        os.makedirs(part_save_dir, exist_ok=True)

        base_filename = f"from_img{fullbody_index}_{part_type}_{part_info['count']}.png"
        base_filepath = os.path.join(part_save_dir, base_filename)
        part_image.save(base_filepath)

        # オリジナル画像のみDB登録 (部位は代表にしない想定)
        add_image_record_db(cursor, new_id, base_filepath, part_type=part_type, video_name=video_name, frame_number=frame_number, is_augmented=False, is_representative=is_representative_flag)
        print(f"  🖼️  ベース画像 '{base_filename}' をDBに登録しました。")

        # テスト用水増し保存ロジック
        if test_aug_saved_flags is not None and not test_aug_saved_flags.get(part_type, True):
            if test_save_root_dir:
                test_dir = os.path.join(test_save_root_dir, part_type)
                test_base_name = f"{new_name}_{part_type}_{part_info['count']}"
                save_test_augmentations(part_image, test_dir, test_base_name)
            test_aug_saved_flags[part_type] = True


# --- モデル初期化関数 ---

def initialize_models(atn_model_path, part_cropper_model_path,load_version=None): # database_root_dir 引数を削除
    """ATNモデルとPartCropperモデルを一度だけ読み込む"""
    global ATN_MODEL, DEVICE, PART_CROPPER # 不要なグローバル変数を削除
    print("--- 個体識別システムのモデル初期化を開始 ---")
    # モデルパス選択ロジック 
    model_path_to_load = atn_model_path # デフォルトは 'model_final.pth'
    
    if load_version is not None:
        # load_versionが指定された場合、アーカイブからパスを構築
        archive_dir = "../retraining/model_archive"
        model_filename = f"model_v{load_version}.pth"
        archive_path = os.path.join(archive_dir, model_filename)
        
        if os.path.exists(archive_path):
            model_path_to_load = archive_path
            print(f"--- 起動オプション: v{load_version} を '{model_path_to_load}' からロードします ---")
        else:
            print(f"--- ⚠️ 警告: 指定されたバージョン v{load_version} が見つかりません。")
            print(f"--- ⚠️ デフォルトの '{model_path_to_load}' を使用します。 ---")

    try:
        ATN_MODEL, DEVICE = load_model(model_path=model_path_to_load)
        PART_CROPPER = PartCropper(model_path=part_cropper_model_path)
        print("--- モデル初期化完了 ---")
    except Exception as e:
        print(f"❌ モデル初期化中にエラーが発生しました: {e}")
        ATN_MODEL = None; DEVICE = None; PART_CROPPER = None # エラー時はNoneを代入
        raise # エラーを再発生