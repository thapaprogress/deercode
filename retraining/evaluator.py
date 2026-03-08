# ファイル名: /app/retraining/evaluator.py

import torch,os,csv, warnings
from PIL import Image
from tqdm import tqdm
import numpy as np
from datetime import datetime
from collections import defaultdict # 混同行列用
import matplotlib.pyplot as plt # グラフ描画用
import seaborn as sns # ヒートマップ描画用
from sklearn.manifold import TSNE # t-SNE用
from sklearn.preprocessing import LabelEncoder # ラベルを数値に変換
from collections import Counter # ログ出力用
import itertools # 組み合わせ生成用
import random
import database 
from model import SimpleCNN, load_or_initialize_model
from dataset import get_transforms
import config # configからCSVパスなどを読み込む
from sklearn.metrics import average_precision_score

def build_gallery(model, device, individual_ids):
    """DBから代表画像パスを取得し、特徴量を計算してギャラリーを構築"""
    print("\n--- 評価用ギャラリーを構築中 (特徴量再計算) ---")
    conn = database.get_db_connection()
    cursor = conn.cursor(dictionary=True)

    gallery_features = []
    gallery_labels = []
    transform_eval = get_transforms(is_train=False)

    # tqdmを使って進捗を表示
    for ind_id in tqdm(individual_ids, desc="Building Gallery"):
        cursor.execute("""
            SELECT file_path, i.name AS individual_name
            FROM images im JOIN individuals i ON im.individual_id = i.id
            WHERE im.individual_id = %s AND im.is_representative = TRUE AND im.part_type = 'fullbody'
        """, (ind_id,))
        results = cursor.fetchall()
        if not results:
            continue

        features_for_this_id = []
        label = results[0]['individual_name'] # どれか1つのラベルを取得
        for row in results:
            try:
                img = Image.open(row['file_path']).convert('RGB')
                img_tensor = transform_eval(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    features_for_this_id.append(model(img_tensor))
            except Exception as e:
                print(f"\n⚠️ ギャラリー画像処理エラー: {row['file_path']}, {e}") # tqdm中でも改行

        if features_for_this_id:
            # 各個体の代表画像の特徴量の平均を使う
            avg_feature = torch.mean(torch.cat(features_for_this_id, dim=0), dim=0, keepdim=True)
            gallery_features.append(avg_feature)
            gallery_labels.append(label)

    cursor.close()
    conn.close()

    if not gallery_features:
        print("⚠️ ギャラリー画像が見つかりません。評価をスキップします。")
        return None, None

    gallery_features = torch.cat(gallery_features, dim=0)
    print(f"✅ ギャラリー構築完了 (計 {len(gallery_labels)} 個体)")
    return gallery_features.to(device), gallery_labels # GPUに送る

def evaluate_accuracy_detailed(model, device, gallery_features, gallery_labels, individual_ids_to_evaluate):
    """モデルの精度を部位ごと・個体ごとに評価 (Rank-5, 混同行列対応) - 修正版"""
    if gallery_features is None:
        return None, None

    print("\n--- モデル精度評価 (詳細) を開始 ---")
    model.eval()
    transform_eval = get_transforms(is_train=False)

    results = {}
    part_types_to_evaluate = ['fullbody', 'face', 'body']
    label_to_index = {label: i for i, label in enumerate(gallery_labels)}
    num_classes = len(gallery_labels)
    confusion_matrices = {part: np.zeros((num_classes, num_classes), dtype=int) for part in part_types_to_evaluate}

    all_ap_scores = defaultdict(list)

    conn = database.get_db_connection()
    cursor = conn.cursor(dictionary=True)

    for part_type in part_types_to_evaluate:
        print(f"--- {part_type} の評価 ---")

        placeholders = ', '.join(['%s'] * len(individual_ids_to_evaluate))
        sql = f"""
            SELECT file_path, i.name AS individual_name
            FROM images im JOIN individuals i ON im.individual_id = i.id
            WHERE im.individual_id IN ({placeholders})
              AND im.is_augmented = FALSE AND im.part_type = %s AND im.is_representative = FALSE
        """
        cursor.execute(sql, tuple(individual_ids_to_evaluate) + (part_type,))
        query_image_paths = cursor.fetchall()

        if not query_image_paths:
            print(f"⚠️ {part_type} のクエリ画像が見つかりません。")
            results[f'all_{part_type}'] = {'correct': 0, 'total': 0, 'accuracy': 0.0, 'rank5': 0.0}
            continue

        correct_count = 0
        rank5_correct_count = 0
        total_count = len(query_image_paths)
        # --- ★★★ 個体別 Rank-1 および Rank-5 正解数用の辞書を追加 ★★★ ---
        per_class_correct_rank1 = {label: 0 for label in gallery_labels}
        per_class_correct_rank5 = {label: 0 for label in gallery_labels}
        per_class_total = {label: 0 for label in gallery_labels}
        # --- ★★★ 追加ここまで ★★★ ---

        with torch.no_grad():
            for row in tqdm(query_image_paths, desc=f"Evaluating {part_type}", leave=False):
                try:
                    img = Image.open(row['file_path']).convert('RGB')
                    img_tensor = transform_eval(img).unsqueeze(0).to(device)
                    true_label = row['individual_name']
                    if true_label not in label_to_index: continue
                    true_label_idx = label_to_index[true_label]

                    query_feature = model(img_tensor)
                    distances = torch.cdist(query_feature, gallery_features).squeeze()
                    pred_idx_rank1 = torch.argmin(distances).item()
                    predicted_label_rank1 = gallery_labels[pred_idx_rank1]

                    # Rank-1 正解カウント
                    is_rank1_correct = (predicted_label_rank1 == true_label)
                    if is_rank1_correct:
                        correct_count += 1
                        if true_label in per_class_correct_rank1:
                            per_class_correct_rank1[true_label] += 1 # 個体別Rank-1カウント

                    # 混同行列の更新
                    confusion_matrices[part_type][true_label_idx, pred_idx_rank1] += 1

                    # Rank-5 評価
                    k = min(5, gallery_features.shape[0])
                    _, topk_indices = torch.topk(distances, k=k, largest=False)
                    topk_labels = [gallery_labels[idx] for idx in topk_indices.cpu().numpy()]
                    is_rank5_correct = (true_label in topk_labels)
                    if is_rank5_correct:
                        rank5_correct_count += 1
                        if true_label in per_class_correct_rank5:
                            per_class_correct_rank5[true_label] += 1 # 個体別Rank-5カウント

                    # 個体別 総数カウント
                    if true_label in per_class_total:
                         per_class_total[true_label] += 1
                    # ☆☆☆ mAP (mean Average Precision) の計算 ☆☆☆
                    try:
                        # 1. 正解ラベルのバイナリリスト(y_true)を作成
                        # (ギャラリーの 'deer10' が正解 'deer10' と一致する箇所が 1, それ以外は 0)
                        y_true = (np.array(gallery_labels) == true_label).astype(int)

                        # 2. スコア(y_scores)を作成 (距離が近いほどスコアが高い = 1.0 - 距離)
                        #    distancesはTensorなので .cpu().numpy() で変換
                        y_scores = 1.0 - distances.cpu().numpy()

                        # 3. このクエリのAverage Precision (AP) を計算
                        ap = average_precision_score(y_true, y_scores)
                        all_ap_scores[part_type].append(ap)
                    except Exception as e:
                        print(f"\n⚠️ mAP計算エラー (Query: {true_label}): {e}")

                except Exception as e: print(f"\n⚠️ クエリ画像処理エラー: {row['file_path']}, {e}")

        # ☆☆☆ mAPの平均 (mAP) を計算 ☆☆☆
        mean_ap = np.mean(all_ap_scores[part_type]) if all_ap_scores[part_type] else 0.0

        # 部位ごとの総合結果を格納
        results[f'all_{part_type}'] = {
            'correct': correct_count, 'total': total_count,
            'accuracy': correct_count / total_count if total_count > 0 else 0.0,
            'rank5': rank5_correct_count / total_count if total_count > 0 else 0.0,
            'mAP': mean_ap # ☆☆☆ mAPを結果に追加 ☆☆☆
        }
        # 個体別の結果を格納
        for label in gallery_labels:
             if per_class_total.get(label, 0) > 0:
                 class_total = per_class_total[label]
                 class_correct_r1 = per_class_correct_rank1.get(label, 0)
                 # ★★★ 個体別 Rank-5 正解数を取得 ★★★
                 class_correct_r5 = per_class_correct_rank5.get(label, 0)
                 results[f'{label}_{part_type}'] = {
                     'correct': class_correct_r1,
                     'total': class_total,
                     'accuracy': class_correct_r1 / class_total if class_total > 0 else 0.0,
                     # ★★★ 個体別 Rank-5 精度を追加 ★★★
                     'rank5': class_correct_r5 / class_total if class_total > 0 else 0.0
                 }

    cursor.close()
    conn.close()

    print(f"--- 評価完了 ---")
    # ☆☆☆ サマリー表示のタイトルを修正 ☆☆☆
    print("\n--- 評価サマリー (Accuracy / Rank-5 Accuracy / mAP) ---")
    for part in part_types_to_evaluate:
        metric_name = f'all_{part}'
        if metric_name in results: 
            # ☆☆☆ mAPをサマリー表示に追加 ☆☆☆
            print(f"  {part:<10}: R1={results[metric_name]['accuracy']:.4f} R5={results[metric_name]['rank5']:.4f} mAP={results[metric_name]['mAP']:.4f} ({results[metric_name]['correct']}/{results[metric_name]['total']})")
        else: print(f"  {part:<10}: N/A")
    return results, confusion_matrices

def write_evaluation_csv(results, model_version, new_individual_names):
    """評価結果をCSVファイルに保存 (バージョン別フォルダ)"""
    if not results:
        print("⚠️ 評価結果がないためCSV保存をスキップします。")
        return

    # バージョンごとのディレクトリパスを作成
    version_dir = os.path.join(config.RESULT_DIR, f"{config.MODEL_VERSION_PREFIX}{model_version}")
    os.makedirs(version_dir, exist_ok=True) # ディレクトリがなければ作成

    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_names_str = "_".join(sorted(new_individual_names)) if new_individual_names else "init"
    filename = f"eval_{config.MODEL_VERSION_PREFIX}{model_version}_trained_{new_names_str}_{timestamp_file}.csv"
    csv_path = os.path.join(version_dir, filename)

    try:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f: # 'w'で新規作成
            # Rank-5列を追加
            header = ['model_version', 'timestamp', 'metric', 'accuracy', 'rank5_accuracy', 'mAP', 'correct', 'total']
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader() # 常にヘッダーを書き込む

            record_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S") # レコード用のタイムスタンプ
            for metric, data in results.items():
                row = {
                    'model_version': f"{config.MODEL_VERSION_PREFIX}{model_version}",
                    'timestamp': record_timestamp,
                    'metric': metric,
                    'accuracy': f"{data['accuracy']:.4f}",
                    'rank5_accuracy': f"{data.get('rank5', 0.0):.4f}", # Rank5がない場合は0.0
                    'mAP': f"{data.get('mAP', 0.0):.4f}",
                    'correct': data['correct'],
                    'total': data['total']
                }
                writer.writerow(row)
        print(f"✅ 評価結果を '{csv_path}' に保存しました。")
    except Exception as e:
        print(f"❌ CSV書き込みエラー: {e}")

def save_confusion_matrix(confusion_matrices, labels, model_version, new_individual_names):
    """混同行列を画像として保存 (バージョン別フォルダ)"""
    if not confusion_matrices or not labels:
        print("⚠️ 混同行列データまたはラベルがないためスキップします。")
        return

    # バージョンごとのディレクトリパスを作成
    version_dir = os.path.join(config.RESULT_DIR, f"{config.MODEL_VERSION_PREFIX}{model_version}")
    os.makedirs(version_dir, exist_ok=True)

    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_names_str = "_".join(sorted(new_individual_names)) if new_individual_names else "init"

    for part_type, matrix in confusion_matrices.items():
        if np.sum(matrix) == 0: # この部位の評価データがなかった場合
            continue

        plt.figure(figsize=(max(8, len(labels)*0.8), max(6, len(labels)*0.6))) # ラベル数に応じてサイズ調整
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title(f"Confusion Matrix ({part_type}) - Model v{model_version} trained {new_names_str}")
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        filename = f"cm_{config.MODEL_VERSION_PREFIX}{model_version}_trained_{new_names_str}_{part_type}_{timestamp_file}.png"
        save_path = os.path.join(version_dir, filename) # 保存パスをバージョンディレクトリ内に変更
        try:
            plt.savefig(save_path)
            print(f"✅ 混同行列 ({part_type}) を '{save_path}' に保存しました。")
        except Exception as e:
            print(f"❌ 混同行列保存エラー ({part_type}): {e}")
        plt.close() # メモリ解放のためプロットを閉じる

def visualize_features_tsne(model, device, individual_ids, model_version, new_individual_names):
    """t-SNE可視化結果を保存 (凡例ソート・マーカー変更・配置修正版)"""
    print("\n--- 特徴量のt-SNE可視化を開始 ---")
    model.eval() # モデルを評価モードに
    transform_eval = get_transforms(is_train=False)
    conn = database.get_db_connection()
    cursor = conn.cursor(dictionary=True)

    features_list = []
    labels_list = []

    # 代表fullbody画像を取得
    placeholders = ', '.join(['%s'] * len(individual_ids))
    sql = f"""
        SELECT file_path, i.name AS individual_name
        FROM images im JOIN individuals i ON im.individual_id = i.id
        WHERE im.individual_id IN ({placeholders}) AND im.is_representative = TRUE AND im.part_type = 'fullbody'
    """
    cursor.execute(sql, tuple(individual_ids))
    image_paths = cursor.fetchall()
    cursor.close()
    conn.close()

    if not image_paths:
        print("⚠️ 可視化対象の代表画像が見つかりません。")
        return

    print(f"  > {len(image_paths)}枚の代表画像の特徴量を計算します...")
    with torch.no_grad():
        for row in tqdm(image_paths, desc="Calculating features for t-SNE", leave=False):
            try:
                img = Image.open(row['file_path']).convert('RGB')
                img_tensor = transform_eval(img).unsqueeze(0).to(device)
                feature = model(img_tensor).cpu().numpy().flatten()
                features_list.append(feature)
                labels_list.append(row['individual_name'])
            except FileNotFoundError:
                print(f"\n⚠️ t-SNE用画像ファイルが見つかりません: {row['file_path']}")
            except Exception as e:
                print(f"\n⚠️ 特徴量計算エラー (t-SNE): {row['file_path']}, {e}")

    if not features_list:
        print("⚠️ 特徴量を計算できませんでした。t-SNEをスキップします。")
        return

    features_np = np.array(features_list)
    labels_np = np.array(labels_list)

    # t-SNE計算
    perplexity_value = min(30.0, max(1.0, features_np.shape[0] - 1.0)) 
    print(f"  > t-SNE計算を実行中 (Perplexity={perplexity_value:.1f})...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity_value)
    try:
        features_2d = tsne.fit_transform(features_np)
    except ValueError as e:
        print(f"❌ t-SNE計算エラー: {e}。サンプル数が少なすぎる可能性があります。スキップします。")
        return

    new_names_str = "_".join(sorted(new_individual_names)) if new_individual_names else "init"

    # --- 描画ロジック (★ ここからが大きな変更点 ★) ---
    plt.figure(figsize=(12, 10))
    sns.set_style("whitegrid") # グラフスタイルを適用

    # 1. 凡例のソート問題を修正 ( 'deer' を除いた数値でソート)
    unique_labels = sorted(list(set(labels_np)), 
                           key=lambda x: int(x.replace('deer','')) if x.replace('deer','').isdigit() else float('inf'))

    # カラーマップを生成

    # カラーマップ・オブジェクトを取得
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("jet")
    # オブジェクトから色のリストを生成
    colors = [cmap(i) for i in np.linspace(0, 1, len(unique_labels))]
    # これで color_map の作成が正しく動作する
    color_map = {label: colors[i] for i, label in enumerate(unique_labels)}
    # 2. 散布図を描画 (マーカー変更ロジック)
    for label in unique_labels:
        indices = [idx for idx, lbl in enumerate(labels_list) if lbl == label]
        
        # --- ★ マーカーを決定 (旧個体:△, 新規個体:○) ★ ---
        if label in new_individual_names:
            marker_shape = 'o' # 新規個体は '○' (circle)
        else:
            marker_shape = '^' # 旧個体は '△' (triangle)
        
        plt.scatter(features_2d[indices, 0], features_2d[indices, 1], 
                    color=color_map[label], # 色をリストとして渡す
                    label=label, 
                    marker=marker_shape,  # ★ 決定したマーカーを使用
                    s=80, alpha=0.9, edgecolors='black', linewidth=0.5)

    plt.title(f"t-SNE Visualization - Model v{model_version} trained {new_names_str}")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.grid(True)

    # 3. 凡例の途切れ問題を修正 (グラフの外側に配置)
    plt.legend(title="Individuals (△=Old, ○=New)", 
               bbox_to_anchor=(1.05, 1), 
               loc='upper left', 
               borderaxespad=0.)
    
    # 凡例用のスペースを確保
    plt.tight_layout(rect=[0, 0, 0.85, 1]) 

    # --- 保存ロジック (変更なし) ---
    version_dir = os.path.join(config.RESULT_DIR, f"{config.MODEL_VERSION_PREFIX}{model_version}")
    os.makedirs(version_dir, exist_ok=True)
    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"tsne_{config.MODEL_VERSION_PREFIX}{model_version}_trained_{new_names_str}_{timestamp_file}.png"
    save_path = os.path.join(version_dir, filename)
    try:
        plt.savefig(save_path, dpi=150) # 解像度を少し上げる
        print(f"✅ t-SNE可視化結果を '{save_path}' に保存しました。")
    except Exception as e:
        print(f"❌ t-SNE可視化グラフ保存エラー: {e}")
    plt.close()