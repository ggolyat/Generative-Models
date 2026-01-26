import numpy as np
import pandas as pd
from pathlib import Path

NPY_FILE_PATH = Path("results", "ddim_steps50_eta1.0_generated_sample.npy")
OUTPUT_CSV_PATH = Path("results", "submission.csv")

def main():
    if not NPY_FILE_PATH.exists():
        print(f"Error: 找不到檔案 {NPY_FILE_PATH}")
        print("請確認你已經執行過 generate_sample.py 並產生了 .npy 檔。")
        return

    print(f"Reading from {NPY_FILE_PATH}...")
    samples = np.load(NPY_FILE_PATH)
    
    if samples.shape != (5000, 2):
        print(f"Warning: 樣本形狀應該是 (5000, 2)，但讀取到的是 {samples.shape}")
        if samples.shape[0] > 5000:
            print("截取前 5000 個點...")
            samples = samples[:5000]
        else:
            print("樣本數不足 5000，可能會導致 Kaggle 評分錯誤！")

    ids = np.arange(1, 5001)
    
    df = pd.DataFrame({
        'ID': [f"{i:04d}" for i in ids],
        'x': samples[:, 0],
        'y': samples[:, 1]
    })

    df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"Successfully created submission file at: {OUTPUT_CSV_PATH}")
    print("Example rows:")
    print(df.head())

if __name__ == "__main__":
    main()