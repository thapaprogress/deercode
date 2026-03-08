# ファイル名: main_processor.py

import os
from PIL import Image
from collections import Counter
import shutil
import re
import traceback
import numpy as np

import Restudy_lib as reid

import database as retraining_db
import config as retraining_config
import csv

# --- ユーザー設定セクション ---

#各種モデル・データへのパス (絶対パスに変換)
script_dir = os.path.dirname(os.path.abspath(__file__))
ATN_MODEL_PATH = os.path.join(script_dir, "ATN_model", "model_final.pth")
PART_CROPPER_MODEL_PATH = os.path.join(script_dir, "..", "partCropper", "weights2.pt")
DATABASE_ROOT_DIR = os.path.join(script_dir, "..", "Test_Data", "deer_data")
BACKGROUND_DIR = os.path.join(script_dir, "..", "Test_Data", "background_images")
#画像ごとの識別閾値 (距離)
#これより距離が近い場合のみ「既知」と判断する
REID_DISTANCE_THRESHOLD = 0.6
#識別結果の判定閾値 (70%ルール)
IDENTIFICATION_THRESHOLD = 0.7
#登録できなかった未知個体の画像を保存する場所
UNREGISTERED_SAVE_DIR = "../Test_Data/unknown_deer" 
#代表画像の上限と多様性閾値
MAX_REPRESENTATIVE_IMAGES = 50
DIVERSITY_THRESHOLD = 0.7
# --- 設定ここまで ---

GALLERY_FEATURES = None # (平均値用)
GALLERY_LABELS = None
GALLERY_STATS = None  # (標準偏差用)

def main(input_dir, video_name, load_version=None, dry_run=False, interactive=True):
    global GALLERY_FEATURES, GALLERY_LABELS, GALLERY_STATS
    print("--- 個体識別処理を開始します ---")
    
    # --- 1.A 初期化 ---
    # Restudy_libの機能を使って、必要なモデルを一度だけ読み込む
    try:
        reid.initialize_models(
            atn_model_path=ATN_MODEL_PATH,
            part_cropper_model_path=PART_CROPPER_MODEL_PATH,
            load_version=load_version
        )
    except Exception as e:
        print(f"❌ モデルの初期化中にエラーが発生しました: {e}")
        return

    # --- 1.B DB接続と動画レコードの確認 ---
    # Dry Run モードでない場合のみDB接続を行う
    if not dry_run:
        conn = reid.get_db_connection()
        cursor = conn.cursor()
        if not reid.ensure_video_exists_db(cursor, video_name):
            conn.close()
            print(f"❌ 動画情報 ({video_name}) の登録失敗により、処理を中断します。")
            return
        conn.commit() 
        cursor.close()
        conn.close()

    GALLERY_FEATURES, GALLERY_LABELS, GALLERY_STATS = reid.load_all_known_features_gallery()
    if GALLERY_FEATURES is None:
        print("⚠️ ギャラリーに学習済み個体が見つからないため、全ての個体を 'unknown' として処理します。")

    # --- 2. 処理対象のグループフォルダを取得 ---
    if not os.path.isdir(input_dir):
        print(f"❌ 入力フォルダが見つかりません: {input_dir}")
        return
        
    group_folders = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    print(f"✅ {len(group_folders)}個のグループフォルダを検出しました。")

    # --- 3. 各グループフォルダを順番に処理 ---
    for folder_name in sorted(group_folders):
        # 既に処理済みのフォルダはスキップ (例: group_1_identified_as_deerA)
        if "identified_as" in folder_name:
            continue

        folder_path = os.path.join(input_dir, folder_name)
        print(f"\n{'='*20} グループ '{folder_name}' の処理を開始 {'='*20}")

        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            print("  > 画像ファイルが見つからないため、スキップします。")
            continue

        identification_results = []
        unknown_images = []

        # --- 4. フォルダ内の各画像を識別 ---
        for img_name in image_files:
            img_path = os.path.join(folder_path, img_name)
            try:
                image = Image.open(img_path).convert("RGB")
                result = reid.identify_individual(
                    image, 
                    GALLERY_FEATURES, # 平均
                    GALLERY_LABELS,   # ラベル
                    GALLERY_STATS,    # ★ 標準偏差
                    REID_DISTANCE_THRESHOLD # 距離閾値
                )
                identification_results.append(result)
                print(f"  - {img_name} -> {result['result_label']} (距離: {result['distance']:.4f}, 外れ値次元: {result.get('outliers', 'N/A')})")
            except Exception as e:
                print(f"  - {img_name} の処理中にエラー: {e}")

        # --- 5.A 総合判定（多数決ロジック） ---
        if not identification_results:
            print("  > 識別結果がないため、判定をスキップします。")
            continue
            
        # 'unknown'を除いたラベルで多数決を行う
        known_labels = [r['result_label'] for r in identification_results if r['result_label'] != "unknown"]
        final_label = "unknown"
        
        if known_labels:
            # 最も多く出現したラベルとその数を取得
            most_common_label, count = Counter(known_labels).most_common(1)[0]
            
            # 閾値を超えているか判定
            if count / len(identification_results) >= IDENTIFICATION_THRESHOLD:
                final_label = most_common_label
        # --- 5B. ユーザー確認ロジック ---
        ai_final_decision = final_label # AIの最終判定を保存
        
        print(f"\n   >>> AIの最終判定: {ai_final_decision}")
        
        # ユーザーに「正解」の入力を求める 
        try:
            # ユーザーに「正解」を尋ねる
            if interactive:
                user_ground_truth = input(f"   >>> [USER VERIFICATION] このグループの「正解」IDを入力 (AI判定が正しい場合はEnter): ").strip()
            else:
                user_ground_truth = ""

            if user_ground_truth == "":
                user_ground_truth = ai_final_decision # Enterが押されたらAIの判定を正解とする
                print(f"   >>> ユーザーがAIの判定 '{ai_final_decision}' を承認しました。")
            else:
                print(f"   >>> ユーザーが正解を '{user_ground_truth}' に修正/確認しました。")

            # AIの判定がユーザーの正解と一致したかを 1/0 で記録
            is_ai_correct = 1 if ai_final_decision == user_ground_truth else 0

        except EOFError:
            print("   >>> ユーザー入力を取得できませんでした。CSVには'N/A'と記録します。")
            user_ground_truth = "N/A"
            is_ai_correct = "N/A" # 1/0 ではなく N/A を記録

        # 投票結果のCSV記録ロジックを追加
        # 1. 必要なデータを集計
        total_images = len(identification_results)
        unknown_count = sum(1 for r in identification_results if r['result_label'] == 'unknown')
        
        known_labels = [r['result_label'] for r in identification_results if r['result_label'] != "unknown"]
        vote_counts = Counter(known_labels)
        
        top_vote_str = "N/A" # 投票がなかった場合
        top_vote_count = 0
        
        if vote_counts:
            # 最も多かった票数を取得
            max_count = vote_counts.most_common(1)[0][1]
            # 最も多かった票数と一致するすべての個体IDを取得 (同数対応)
            top_voted_ids = [label for label, count in vote_counts.items() if count == max_count]
            
            top_vote_str = ", ".join(top_voted_ids) # 例: "deer10" または "deer10, deer8"
            top_vote_count = max_count

        # 2. CSVファイルパスを定義 (/app/Main/identification_log.csv)
        csv_path = "identification_log.csv" 
        file_exists = os.path.isfile(csv_path)

        # 3. CSVに追記
        try:
            with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
                fieldnames = [
                    'load_version',       # ★ 読み込んだモデル
                    'video_name', 
                    'group_name', 
                    'final_decision',     # 最終判定 (unknown/deer10)
                    'top_voted_id(s)',  # 最多票の個体
                    'top_vote_count',   # 最多票の数
                    'unknown_count',    # unknownと判定された枚数
                    'total_images',      # 判別した枚数
                    'is_ai_correct'    # ★ 1 (一致) or 0 (不一致)
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)

                if not file_exists:
                    writer.writeheader() # ファイルがなければヘッダーを書き込む

                writer.writerow({
                    'load_version': load_version,
                    'video_name': video_name,
                    'group_name': folder_name,
                    'final_decision': final_label,
                    'top_voted_id(s)': top_vote_str,
                    'top_vote_count': top_vote_count,
                    'unknown_count': unknown_count,
                    'total_images': total_images,
                    'is_ai_correct': is_ai_correct
                })
            
            print(f" ✅ 識別ログを '{csv_path}' に追記しました。")

        except Exception as e:
            print(f" ❌ 識別ログのCSV保存中にエラーが発生しました: {e}")
            
        if dry_run:
            print("\n--- ❗ DRY RUN モード: DB保存とフォルダ名変更をスキップします ---")
            continue

        # --- 6. 判定結果のデータベース反映処理 ---
        conn = None
        cursor = None
        try:
            # DB操作が必要な場合は、最初に接続を確立する
            if final_label != "unknown" or (final_label == "unknown" and image_files):
                conn = reid.get_db_connection()
                cursor = conn.cursor(dictionary=True)

            # --- [ケースA] 既知個体として識別された場合 ---
            if final_label != "unknown":
                print(f"  > このグループは既知個体 '{final_label}' と認識されました。目撃情報をDBに記録します。")

                cursor.execute("SELECT id FROM individuals WHERE name = %s", (final_label,))
                individual_record = cursor.fetchone()

                if individual_record:
                    individual_id = individual_record['id']

                    # --- 代表画像の追加ロジック (ループ内で完結) ---
                    MAX_REPRESENTATIVE_IMAGES = 50
                    DIVERSITY_THRESHOLD = 0.4 #0.7だと新規データが少ない場合に代表画像が1枚になり標準偏差が出せない

                    # 1. 既存の代表画像の特徴量を取得 (メモリにロード, 再計算方式)
                    representative_features_memory = reid.get_representative_features(cursor, individual_id)
                    print(f"  > 現在の代表画像数: {len(representative_features_memory)} / {MAX_REPRESENTATIVE_IMAGES}")

                    # 2. 新しい目撃画像をループ処理し、DB登録と代表候補検討
                    image_record_count = 0
                    for img_name in image_files:
                        file_path = os.path.join(folder_path, img_name)
                        try: img = Image.open(file_path).convert("RGB")
                        except Exception as e: print(f"⚠️ 画像読み込みエラー ({img_name}): {e}"); continue

                        frame_num_match = re.search(r'frame_(\d+)', img_name) # アンダースコアを追加
                        frame_num = int(frame_num_match.group(1)) if frame_num_match else None

                        is_representative_flag = False

                        # 3. 代表画像が上限未満の場合のみ、追加を検討
                        if len(representative_features_memory) < MAX_REPRESENTATIVE_IMAGES:
                            try:
                                current_feature = reid.get_feature_vector(img)
                                # 既存代表との距離を比較 (メモリ上のリストと比較)
                                if not representative_features_memory or min([np.linalg.norm(current_feature - rep_feat) for rep_feat in representative_features_memory]) > DIVERSITY_THRESHOLD:
                                    is_representative_flag = True
                                    representative_features_memory.append(current_feature) # メモリリストも更新
                                    print(f"  > ✨ 新しい代表画像候補を発見: {img_name}")
                            except Exception as e: print(f"⚠️ 特徴量計算/比較エラー ({img_name}): {e}")

                        # 4. DBに画像情報を登録 (決定したフラグを直接渡す)
                        inserted_image_id = reid.add_image_record_db(
                            cursor, individual_id, file_path, part_type='fullbody',
                            video_name=video_name, frame_number=frame_num,
                            is_augmented=False, is_representative=is_representative_flag # フラグを直接設定
                        )
                        image_record_count += 1 if inserted_image_id is not None else 0

                    print(f"  > ✅ {image_record_count} / {len(image_files)} 件の目撃情報をDBに記録しました。")
                else:
                    print(f"  > ⚠️ 警告: DB内に個体 '{final_label}' が見つからなかったため、記録をスキップしました。")

                # ケースAの処理が正常に完了したらコミット
                if conn: conn.commit()

            # --- [ケースB] 未知個体(unknown)と判定された場合 ---
            elif final_label == "unknown":
                if image_files:
                    print(f"  > 'unknown'と判定されました。グループ内の全 {len(image_files)} 枚を新規個体として自動登録します。")

                    new_id, new_name = reid.create_new_deer_entry_db(cursor)

                    base_path = os.path.join(DATABASE_ROOT_DIR, new_name)
                    fullbody_path = os.path.join(base_path, 'fullbody')
                    for path in [base_path, fullbody_path, os.path.join(base_path, 'face'), os.path.join(base_path, 'body')]: os.makedirs(path, exist_ok=True)
                    test_save_root = os.path.join("../Test_Data/inflation_results", video_name)
                    test_augmentation_saved = {'fullbody': False, 'face': False, 'body': False}

                    # --- 代表選定ロジック (ループ内で完結) ---
                    MAX_REPRESENTATIVE_IMAGES = 50
                    DIVERSITY_THRESHOLD = 0.7
                    representative_features_memory = [] # メモリ上の特徴量リスト
                    image_record_count = 0

                    for i, img_name in enumerate(image_files):
                        img_path = os.path.join(folder_path, img_name)
                        try: img = Image.open(img_path).convert("RGB")
                        except Exception as e: print(f"⚠️ 画像読み込みエラー ({img_name}): {e}"); continue

                        # アンダースコアも考慮するように正規表現を変更 (frame_ の後に数字)
                        frame_num_match = re.search(r'frame_(\d+)', img_name) # アンダースコアを追加
                        frame_num = int(frame_num_match.group(1)) if frame_num_match else None
                        is_representative_flag = False

                        # 代表画像が上限未満の場合のみ、選定を試みる
                        # if len(representative_features_memory) < MAX_REPRESENTATIVE_IMAGES:
                        #     try:
                        #         current_feature = reid.get_feature_vector(img)
                        #         # 既存代表との距離を比較 (メモリ上のリストと比較)
                        #         if not representative_features_memory or min([np.linalg.norm(current_feature - rep_feat) for rep_feat in representative_features_memory]) > DIVERSITY_THRESHOLD:
                        #             is_representative_flag = True
                        #             representative_features_memory.append(current_feature) # メモリリストに追加
                        #     except Exception as e: print(f"⚠️ 特徴量計算/比較エラー ({img_name}): {e}")

                        # 【修正】多様性チェックを「枚数確保」優先に変更
                        # メモリ内の代表画像が10枚集まるまでは、どんなに似ていても無条件で採用する
                        if len(representative_features_memory) < 10:
                             is_representative_flag = True
                             # 特徴量計算（DB登録用には使わないが、メモリ更新用に必要）
                             try:
                                 current_feature = reid.get_feature_vector(img)
                                 representative_features_memory.append(current_feature)
                             except Exception as e:
                                 print(f"⚠️ 特徴量計算エラー: {e}")

                        # 10枚以上集まった後は、従来どおり「違いがある場合」のみ追加（上限50枚まで）
                        elif len(representative_features_memory) < MAX_REPRESENTATIVE_IMAGES:
                            try:
                                current_feature = reid.get_feature_vector(img)
                                # 既存代表との距離を比較
                                if min([np.linalg.norm(current_feature - rep_feat) for rep_feat in representative_features_memory]) > DIVERSITY_THRESHOLD:
                                    is_representative_flag = True
                                    representative_features_memory.append(current_feature)
                            except Exception as e: print(f"⚠️ 特徴量計算/比較エラー ({img_name}): {e}")



                        # オリジナル全身画像の保存とDB登録 (決定したフラグを直接渡す)
                        file_base = f"{new_name}_original_from_img{i}"
                        normal_path = os.path.join(fullbody_path, f"{file_base}_normal.png")
                        img.save(normal_path)
                        inserted_image_id = reid.add_image_record_db(
                            cursor, new_id, normal_path, part_type='fullbody',
                            video_name=video_name, frame_number=frame_num,
                            is_augmented=False, is_representative=is_representative_flag # フラグを直接設定
                        )
                        image_record_count += 1 if inserted_image_id is not None else 0

                        # fullbodyのテスト保存 (先着1回のみ)
                        if not test_augmentation_saved['fullbody']:
                            test_dir_fullbody = os.path.join(test_save_root, "fullbody")
                            reid.save_test_augmentations(img, test_dir_fullbody, file_base)
                            test_augmentation_saved['fullbody'] = True

                        # 部位画像の登録 (部位は代表にしない想定)
                        reid.crop_and_register_parts_db(
                            cursor=cursor, image_pil=img, base_save_dir=base_path, new_id=new_id, new_name=new_name,
                            video_name=video_name, frame_number=frame_num, fullbody_index=i,
                            is_representative_flag=False, # 部位は代表にしない
                            test_save_root_dir=test_save_root, test_aug_saved_flags=test_augmentation_saved
                        )
                    print(f"  > ✅ {image_record_count} / {len(image_files)} 件のオリジナル全身画像をDBに記録しました。")
                    print(f"  > ✨ うち {len(representative_features_memory)} 枚を代表画像として設定しました。")

                    print(f"\n--- 新規個体 '{new_name}' のDB登録が完了しました ---")
                    if conn: conn.commit()

                # --- [ケースC] 'unknown'判定だが、処理する画像ファイルがない場合 ---
                else:
                    print("  > 'unknown'と判定されましたが、対象画像がないためスキップします。")

        # --- エラーハンドリングと接続クローズ ---
        except Exception as e:
            print(f"  > ❗ DB処理中に致命的なエラーが発生しました: {e}")
            print("\n--- TRACEBACK START ---")
            traceback.print_exc()
            print("--- TRACEBACK END ---\n")
            if conn:
                try: conn.rollback(); print("  > ロールバックを実行しました。")
                except Exception as rb_e: print(f"  > ロールバック中にエラー: {rb_e}")
        finally:
            if cursor:
                try: cursor.close()
                except Exception as c_e: print(f"  > カーソルクローズエラー: {c_e}")
            if conn and conn.is_connected():
                try: conn.close()
                except Exception as cn_e: print(f"  > 接続クローズエラー: {cn_e}")

        # --- 7. 結果をフォルダ名に反映 ---
        try:
            new_folder_name = f"{folder_name}_identified_as_{final_label}"
            new_folder_path = os.path.join(input_dir, new_folder_name)
            shutil.move(folder_path, new_folder_path)
            print(f"  ✅ フォルダ名を '{new_folder_name}' に更新しました。")
        except Exception as e:
            print(f"  > ❗ フォルダ名の変更中にエラー: {e}")
        
    if dry_run:
        print(f"\n{'='*20} DRY RUN が完了しました {'='*20}")
    else:
        print(f"\n{'='*20} 全ての処理が完了しました {'='*20}")

if __name__ == "__main__":
   # このファイルを直接実行した場合のテスト用パス
    test_input_dir = "grouped_output/deer_sample_video_2/filtered_images"
    main(input_dir=test_input_dir) 