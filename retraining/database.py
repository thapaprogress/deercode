# ファイル名: /app/retraining/database.py
import os
import numpy as np
import mysql.connector
from config import DB_CONFIG, FEATURE_DIM

def get_db_connection():
    """データベース接続を取得"""
    return mysql.connector.connect(**DB_CONFIG)

def get_untrained_individuals():
    """未学習の個体リストを取得 (IDと名前)"""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT id, name FROM individuals WHERE is_trained = FALSE ORDER BY id")
    untrained_individuals = cursor.fetchall()
    cursor.close()
    conn.close()
    print(f"✅ DBから未学習の新規個体を {len(untrained_individuals)} 体検出しました。")
    return untrained_individuals

def get_trained_individuals():
    """学習済みの個体IDリストを取得"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM individuals WHERE is_trained = TRUE ORDER BY id")
    trained_ids = [item[0] for item in cursor.fetchall()]
    cursor.close()
    conn.close()
    print(f"✅ DBから学習済みの旧個体を {len(trained_ids)} 体検出しました。")
    return trained_ids

def mark_individuals_as_trained(individual_ids_to_mark):
    """指定されたIDリストの is_trained フラグを TRUE に更新"""
    if not individual_ids_to_mark: return
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        placeholders = ', '.join(['%s'] * len(individual_ids_to_mark))
        sql = f"UPDATE individuals SET is_trained = TRUE WHERE id IN ({placeholders})"
        cursor.execute(sql, tuple(individual_ids_to_mark))
        conn.commit()
        print(f"✅ {len(individual_ids_to_mark)} 体の個体の is_trained フラグを TRUE に更新しました (IDs: {individual_ids_to_mark})。")
    except Exception as e:
        conn.rollback(); print(f"❌ is_trained フラグ更新エラー: {e}")
    finally:
        cursor.close(); conn.close()

def get_latest_model_version():
    """バージョン記録ファイルから最新のモデルバージョン番号を取得"""
    version_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_version.txt")
    try:
        with open(version_file, 'r') as f:
            version = int(f.read().strip())
            return version
    except FileNotFoundError:
        print(f"⚠️ バージョンファイル '{version_file}' が見つかりません。バージョン 0 とします。")
        return 0 # ファイルがなければバージョン0から開始
    except ValueError:
        print(f"⚠️ バージョンファイル '{version_file}' の内容が不正です。バージョン 0 とします。")
        return 0
    except Exception as e:
         print(f"❌ バージョンファイル読み込みエラー: {e}")
         return 0 # エラー時も0を返す

def save_new_model_version(version):
    """新しいモデルバージョン番号をファイルに保存"""
    version_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_version.txt")
    try:
        # 保存先ディレクトリが存在しない場合は作成
        os.makedirs(os.path.dirname(version_file), exist_ok=True)
        with open(version_file, 'w') as f:
            f.write(str(version))
        # print(f"✅ 新しいモデルバージョン ({version}) をファイルに保存しました。") # ログが多いのでコメントアウトも可
    except Exception as e:
        print(f"❌ モデルバージョン保存エラー: {e}")

def get_image_paths_for_training(new_individual_ids, old_individual_ids, representative_count, part_sample_count):
    """再学習に必要な画像パスのリストを取得"""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    all_image_paths = []
    total_old_images = 0

    # 1. 新規個体の全オリジナル画像
    if new_individual_ids:
        placeholders = ', '.join(['%s'] * len(new_individual_ids))
        sql = f"SELECT file_path, i.name AS individual_name FROM images im JOIN individuals i ON im.individual_id = i.id WHERE im.individual_id IN ({placeholders}) AND im.is_augmented = FALSE"
        cursor.execute(sql, tuple(new_individual_ids))
        results = cursor.fetchall()
        print(f"✅ 新規個体 ({len(new_individual_ids)}体): {len(results)} 件のオリジナル画像パスを取得。")
        for row in results: all_image_paths.append((row['file_path'], row['individual_name']))

    # 2. 旧個体の代表/サンプリング画像
    if old_individual_ids:
        for old_id in old_individual_ids:
            count_this_id = 0
            # a) 代表fullbody
            cursor.execute("SELECT file_path, i.name AS individual_name FROM images im JOIN individuals i ON im.individual_id = i.id WHERE im.individual_id = %s AND im.is_representative = TRUE AND im.part_type = 'fullbody' LIMIT %s", (old_id, representative_count))
            results = cursor.fetchall(); count_this_id += len(results)
            for row in results: all_image_paths.append((row['file_path'], row['individual_name']))
            # b) faceランダムサンプリング
            cursor.execute("SELECT file_path, i.name AS individual_name FROM images im JOIN individuals i ON im.individual_id = i.id WHERE im.individual_id = %s AND im.is_augmented = FALSE AND im.part_type = 'face' ORDER BY RAND() LIMIT %s", (old_id, part_sample_count))
            results = cursor.fetchall(); count_this_id += len(results)
            for row in results: all_image_paths.append((row['file_path'], row['individual_name']))
            # c) bodyランダムサンプリング
            cursor.execute("SELECT file_path, i.name AS individual_name FROM images im JOIN individuals i ON im.individual_id = i.id WHERE im.individual_id = %s AND im.is_augmented = FALSE AND im.part_type = 'body' ORDER BY RAND() LIMIT %s", (old_id, part_sample_count))
            results = cursor.fetchall(); count_this_id += len(results)
            for row in results: all_image_paths.append((row['file_path'], row['individual_name']))
            total_old_images += count_this_id
        print(f"✅ 旧個体 ({len(old_individual_ids)}体): 代表/サンプリング画像パスを計 {total_old_images} 件取得。")

    cursor.close(); conn.close()
    if not all_image_paths: raise ValueError("❌ 学習対象の画像パスが1件も見つかりませんでした。")
    print(f"➡️  合計 {len(all_image_paths)} 件の画像パスを学習に使用します。")
    return all_image_paths

def get_all_individuals():
    """全個体のIDと名前を取得"""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT id, name FROM individuals ORDER BY id")
    individuals = cursor.fetchall()
    cursor.close(); conn.close()
    return individuals

# --- 特徴量ベクトル関連 ---
def save_multiple_feature_vectors(feature_data_list):
    """
    複数の特徴量ベクトルをfeaturesテーブルに一括で保存/更新 (UPSERT)。
    Args:
        feature_data_list (list): [{'image_id': id, 'feature': np_array, 'model_version': ver}, ...] のリスト
    """
    if not feature_data_list:
        print("⚠️ 保存対象の特徴量データがないため、一括保存をスキップします。")
        return 0

    conn = get_db_connection()
    cursor = conn.cursor()
    saved_count = 0
    try:
        sql = """
            INSERT INTO features (image_id, feature_vector, model_version) 
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE 
                feature_vector = VALUES(feature_vector), 
                model_version = VALUES(model_version)
        """
        
        # executemany用にデータを整形 [(image_id, feature_blob, model_version), ...]
        values_to_insert = []
        for data in feature_data_list:
             try:
                 feature_blob = data['feature'].astype(np.float32).tobytes()
                 values_to_insert.append((data['image_id'], feature_blob, data['model_version']))
             except Exception as e:
                 print(f"⚠️ 特徴量データ整形エラー (image_id={data.get('image_id','N/A')}): {e}")

        if values_to_insert:
            # executemanyで一括実行
            cursor.executemany(sql, values_to_insert)
            conn.commit()
            saved_count = len(values_to_insert) # 成功した件数として記録
            print(f"✅ {saved_count} 件の特徴量を一括で保存/更新しました。")
        else:
             print("⚠️ 有効な特徴量データがなかったため、保存は行われませんでした。")

    except Exception as e:
        conn.rollback()
        print(f"❌ 特徴量の一括保存/更新エラー: {e}")
        # エラー発生時は0件保存として返す
        saved_count = 0 
    finally:
        cursor.close()
        conn.close()
    return saved_count # 実際に保存を試みた件数を返す

# ☆☆☆ V5 (EWC) のFIM計算のために、この関数を追記 ☆☆☆

def get_all_original_image_paths(individual_ids):
    """
    指定された個体IDについて、「オリジナル」の（is_augmented = FALSE）
    画像パス（fullbody, face, body全て）を「全て」取得する。
    FIM計算用の関数。
    """
    if not individual_ids:
        return []

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    all_image_paths = []

    try:
        placeholders = ', '.join(['%s'] * len(individual_ids))
        # is_representative や LIMIT によるサンプリングを「行わない」
        sql = f"""
            SELECT file_path, i.name AS individual_name 
            FROM images im JOIN individuals i ON im.individual_id = i.id 
            WHERE im.individual_id IN ({placeholders}) 
            AND im.is_augmented = FALSE
        """
        cursor.execute(sql, tuple(individual_ids))
        results = cursor.fetchall()
        
        for row in results: 
            all_image_paths.append((row['file_path'], row['individual_name']))
            
        print(f"✅ FIM計算用: 旧個体 ({len(individual_ids)}体) のオリジナル全画像 {len(results)} 件を取得。")

    except Exception as e:
        print(f"❌ FIM計算用の画像パス取得エラー: {e}")
    finally:
        cursor.close()
        conn.close()
    
    if not all_image_paths: 
        raise ValueError("❌ FIM計算用の旧個体画像が1件も見つかりませんでした。")
        
    return all_image_paths