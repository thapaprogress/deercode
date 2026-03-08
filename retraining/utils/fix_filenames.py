import os
import database
import glob

def fix_filenames_and_db():
    print("="*60)
    print(" 🏷️ Fixing Filenames and DB Paths (Adding _face/_body)")
    print("="*60)

    conn = database.get_db_connection()
    cursor = conn.cursor()

    # 念のため part カラムも復活させておく（コードが使うかもしれないので）
    try:
        cursor.execute("ALTER TABLE images ADD COLUMN part VARCHAR(50)")
    except:
        pass # すでにある場合は無視

    base_dir = "/Test_Data/deer_data"
    
    # deer17 〜 deer30 を処理
    for i in range(17, 31):
        ind_name = f"deer{i}"
        print(f"Processing {ind_name}...")
        
        # face と body フォルダをチェック
        for part in ["face", "body"]:
            folder = os.path.join(base_dir, ind_name, part)
            if not os.path.exists(folder):
                continue
            
            files = glob.glob(os.path.join(folder, "*"))
            count = 0
            
            for fpath in files:
                fname = os.path.basename(fpath)
                
                # ファイル名に part名 (face/body) が入っていなければ、リネームする
                if part not in fname:
                    name_part, ext = os.path.splitext(fname)
                    new_fname = f"{name_part}_{part}{ext}"
                    new_fpath = os.path.join(folder, new_fname)
                    
                    try:
                        # 1. ファイルの実名を変更
                        os.rename(fpath, new_fpath)
                        
                        # 2. DBのパスを更新
                        cursor.execute("""
                            UPDATE images 
                            SET file_path = %s, part = %s 
                            WHERE file_path = %s
                        """, (new_fpath, part, fpath))
                        
                        count += 1
                    except Exception as e:
                        print(f"   ❌ Error renaming {fname}: {e}")
                else:
                    # 名前が合っていれば、partカラムだけ更新
                    cursor.execute("UPDATE images SET part=%s WHERE file_path=%s", (part, fpath))

            if count > 0:
                print(f"   -> Renamed {count} images in /{part}")

        # fullbody も partカラムを埋めておく
        cursor.execute(f"UPDATE images SET part='fullbody' WHERE file_path LIKE '%/{ind_name}/fullbody/%'")
        
    conn.commit()
    conn.close()
    print("\n✅ All filenames fixed!")

if __name__ == "__main__":
    fix_filenames_and_db()