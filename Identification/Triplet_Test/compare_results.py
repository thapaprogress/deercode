import pandas as pd
import os

def load_and_process_result(filepath):
    df = pd.read_csv(filepath)
    max_result = df['result'].max()

    avg_acc_by_region = df.groupby('region')['top1_acc'].sum() / max_result
    return avg_acc_by_region, max_result

def main():
    base_dir = r"C:\Users\ken2a\Desktop\Gautam\system\Identification\Triplet_Test"
    paths = {
        'APT': os.path.join(base_dir, 'APT_result', 'eval_result.csv'),
        'HardAPT': os.path.join(base_dir, 'HardAPT_result', 'eval_result.csv')
    }

    for name, path in paths.items():
        if not os.path.exists(path):
            print(f"{name} のファイルが見つかりません: {path}")
            continue

        avg_acc, trials = load_and_process_result(path)

        print(f"\n=== {name} 結果 ===")
        print(f"試行回数: {trials}")
        for region in ['face', 'body', 'legs']:
            acc = avg_acc.get(region, float('nan')) *100
            print(f"{region} 平均 top1_acc: {acc:.1f}%")

if __name__ == "__main__":
    main()
