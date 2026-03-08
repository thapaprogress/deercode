import os
import glob
import database

def safe_register_final():
    print("="*60)
    print(" 🛡️ Safe Registration Final (Targeting ONLY deer17-30)")
    print("="*60)

    # Docker内での絶対パスを固定
    base_dir = "/Test_Data/deer_data"
    
    if not os.path.exists(base_dir):
        print(f"❌ Error: Folder '{base_dir}' not found inside Docker.")
        return

    # 対象範囲の入力
    try:
        start_id = int(input("Start ID (e.g., 17): ").strip())
        end_id   = int(input("End ID   (e.g., 30): ").strip())
    except ValueError:
        print("❌ Error: Please enter numbers.")
        return

    conn = database.get_db_connection()
    cursor = conn.cursor()

    try:
        # 1. 準備：ビデオID確保
        cursor.execute("SELECT id FROM videos WHERE video_name = 'dummy_dataset'")
        row = cursor.fetchone()
        if not row:
            print("✨ Creating dummy video entry...")
            cursor.execute("""
                INSERT INTO videos (video_name, location, recorded_at, season)
                VALUES ('dummy_dataset', 'internet', NOW(), 'Unknown')
            """)

        # 2. 安全なクリーンアップ（名指しで削除）
        target_names = [f"deer{i}" for i in range(start_id, end_id + 1)]
        if not target_names:
            print("❌ No targets selected.")
            return

        print(f"\n[Cleaning up previous data for: {target_names[0]} ... {target_names[-1]}]")
        
        placeholders = ','.join(['%s'] * len(target_names))
        
        # 画像削除
        cursor.execute(f"""
            DELETE FROM images WHERE individual_id IN 
            (SELECT id FROM individuals WHERE name IN ({placeholders}))
        """, target_names)
        
        # 個体削除
        cursor.execute(f"DELETE FROM individuals WHERE name IN ({placeholders})", target_names)
        
        conn.commit()
        print("   -> Cleanup complete (Safe mode).")

        # 3. 登録ループ
        total_images_count = 0
        
        for i in range(start_id, end_id + 1):
            ind_name = f"deer{i}"
            step_num = i - 10  # deer17 -> Step 7...
            
            print(f"\n🔍 Processing {ind_name} (Step {step_num})")
            
            # 個体登録
            cursor.execute("""
                INSERT INTO individuals (name, entry_step, dummy_flag)
                VALUES (%s, %s, 1)
            """, (ind_name, step_num))
            individual_id = cursor.lastrowid
            
            # 各部位の登録 (フォルダ名とDB上のpart_type名を対応付け)
            parts = {
                "fullbody": "fullbody",
                "full_body": "fullbody",
                "face": "face",
                "body": "body"
            }
            
            ind_path = os.path.join(base_dir, ind_name)
            
            for folder_name, db_part_type_name in parts.items():
                part_dir = os.path.join(ind_path, folder_name)
                
                if not os.path.exists(part_dir):
                    continue

                image_files = glob.glob(os.path.join(part_dir, "*"))
                image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

                if not image_files:
                    continue

                count = 0
                for img_path in image_files:
                    save_path = os.path.abspath(img_path)
                    
                    # ★重要: フォルダ名をそのまま part_type として使う
                    detected_part_type = db_part_type_name
                    is_rep = 1 if detected_part_type == "fullbody" else 0
                    
                    # part_type カラムを使用（partカラムがある場合はそちらも埋める）
                    # 念のため両方のカラムに対応させる書き方
                    try:
                        cursor.execute("""
                            INSERT INTO images (
                                individual_id, source_video, file_path, 
                                part_type, part, is_representative, is_augmented
                            )
                            VALUES (%s, 'dummy_dataset', %s, %s, %s, %s, 0)
                        """, (individual_id, save_path, detected_part_type, detected_part_type, is_rep))
                    except:
                        # もし part カラムがない古いDB構造なら、part_type だけ入れる
                        cursor.execute("""
                            INSERT INTO images (
                                individual_id, source_video, file_path, 
                                part_type, is_representative, is_augmented
                            )
                            VALUES (%s, 'dummy_dataset', %s, %s, %s, 0)
                        """, (individual_id, save_path, detected_part_type, is_rep))

                    count += 1
                
                total_images_count += count
                print(f"      - {folder_name}: Registered {count} images (Label: {detected_part_type})")

        conn.commit()
        print("\n" + "="*60)
        print(f" 🎉 Safe Registration Complete!")
        print(f"    Total Images Added: {total_images_count}")
        print("="*60)

        # 4. 最終確認
        print("\n[Check] deer18 stats:")
        cursor.execute("SELECT id FROM individuals WHERE name='deer18'")
        row = cursor.fetchone()
        if row:
            chk_id = row[0]
            # part_type で集計
            cursor.execute(f"SELECT part_type, COUNT(*) FROM images WHERE individual_id={chk_id} GROUP BY part_type")
            stats = cursor.fetchall()
            print(f"   {stats}")
        else:
             print("   deer18 not found.")

    except Exception as e:
        conn.rollback()
        print(f"\n❌ Critical Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()

if __name__ == "__main__":
    safe_register_final()