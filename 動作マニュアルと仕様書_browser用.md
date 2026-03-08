# シカ個体識別システム 動作マニュアルと仕様書

------------------------------------------------------------------------

# 1. 起動手順

## 1.1 Docker起動

古いコンテナを削除

``` bash
docker rm -f deer_experiment
```

コンテナ起動

``` bash
docker run -it --gpus all --add-host=host.docker.internal:host-gateway -v "C:\Users\gauta\Desktop\gautam_lab:/app" -v "C:\Users\gauta\Desktop\gautam_lab\Test_Data:/Test_Data" --name deer_experiment deer_reid_v1 /bin/bash
```

------------------------------------------------------------------------

## 1.2 VSCode

コンテナに接続

接続後のディレクトリ

    /app

------------------------------------------------------------------------

## 1.3 XAMPP起動

ApacheとMySQLを起動

DBアクセス

http://localhost/phpmyadmin/index.php?route=/database/structure&db=deer_identification_db

------------------------------------------------------------------------

# 2. 実際の運用手順

## 2.1 動画から個体識別

``` bash
cd Main

python run_pipeline.py --video "../Test_Data/videos/test_videos/deer11_12_test1.mp4" --load_version 4 --dry_run
```

### オプション

  オプション       説明
  ---------------- ----------------
  --video          動画パス
  --load_version   過去モデル使用
  --dry_run        DB保存しない

------------------------------------------------------------------------

## 2.2 再学習

``` bash
cd retraining

python retrain_main_Distillation.py
```

------------------------------------------------------------------------

# 3. フォルダ構成

## 3.1 ルートフォルダ

    gautam_lab/

  フォルダ        説明
  --------------- --------------
  .devcontainer   コンテナ設定
  partCropper     検出モデル
  Main            メイン処理
  retraining      再学習
  Test_Data       テストデータ

------------------------------------------------------------------------

# 4. Mainフォルダ

    Main/

## ATN_model

  ファイル          説明
  ----------------- ----------------
  model.py          モデル読み込み
  model_final.pth   学習済モデル

------------------------------------------------------------------------

## grouped_output

グルーピング結果保存

------------------------------------------------------------------------

## TrackingSystem

追跡処理

ByteTrack使用

------------------------------------------------------------------------

## Utils

ユーティリティ

  ファイル           説明
  ------------------ --------
  part_cropper.py    検出
  image_augment.py   水増し

------------------------------------------------------------------------

## run_pipeline.py

全処理実行

処理内容

-   追跡
-   グループ化
-   個体識別
-   DB登録

------------------------------------------------------------------------

# 5. retrainingフォルダ

    retraining/

  ファイル                       説明
  ------------------------------ ------------
  model_archive                  モデル保存
  Config.py                      設定
  Database.py                    DB
  evaluator.py                   評価
  model.py                       モデル
  retrain_main_Distillation.py   再学習

------------------------------------------------------------------------

# 6. Test_Dataフォルダ

    Test_Data/

  フォルダ            説明
  ------------------- ----------
  Deerdata            シカ画像
  videos              動画
  inflation_results   水増し
  unknown_deer        未識別

------------------------------------------------------------------------

# 7. videosフォルダ

  フォルダ            説明
  ------------------- ----------
  production_videos   学習
  sample_videos       サンプル
  test_videos         テスト

------------------------------------------------------------------------

# 8. 注意事項

Deer18以降

実運用では使用しない

（実験用）

------------------------------------------------------------------------

# 作成者

Gautam Lab
