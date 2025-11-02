#!/usr/bin/env python3
"""
scripts/diagnose_outliers.py

実験のメインログファイルを解析し、推論時に検出された「外挿（extrapolation）」
イベントが発生した原子をすべて特定し、そのリストを outliers.csv に出力する。
"""
import sys
import re
from pathlib import Path
import pandas as pd
import argparse

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"

def log(message, level="INFO"):
    colors = {"INFO": GREEN, "DEBUG": CYAN, "WARN": YELLOW, "ERROR": RED}
    print(f"{colors.get(level, RESET)}[{level}]{RESET} {message}")

def parse_extrapolation_log(log_file_path: Path):
    """推論ログから外挿イベントを抽出し、原子の情報をリストとして返す"""
    outliers = []
    if not log_file_path.exists():
        log(f"Log file not found at: {log_file_path}", level="ERROR")
        return outliers

    # 外挿ログのパターンを正規表現で定義
    extrapolation_pattern = re.compile(
        r"Extrapolation in '(?P<file_name>.*\.npz)', "
        r"atom_idx=(?P<atom_index>\d+) "
        r"\((?P<species>\w+)\), .*"
    )
    
    log(f"Parsing log file for extrapolation events: {log_file_path}")
    with open(log_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if "Extrapolation in" in line:
                match = extrapolation_pattern.search(line)
                if match:
                    data = match.groupdict()
                    outliers.append({
                        'file': data['file_name'],
                        'atom_index': int(data['atom_index']),
                        'species': data['species']
                    })
    
    # 重複を削除
    if outliers:
        df = pd.DataFrame(outliers)
        df_unique = df.drop_duplicates().sort_values(by=['file', 'atom_index']).reset_index(drop=True)
        return df_unique.to_dict('records')
    return []

def main():
    parser = argparse.ArgumentParser(description="Diagnose outlier atoms by parsing extrapolation logs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the experiment's checkpoint directory.")
    parser.add_argument('--log-file', '-l', type=Path, required=True,
                        help="Path to the main experiment log file to parse.")
    args = parser.parse_args()

    outlier_data = parse_extrapolation_log(args.log_file)
    
    output_csv_path = args.checkpoint_dir / "outliers.csv"

    if not outlier_data:
        log("No extrapolation events found in the log file.")
        # 後続のスクリプトが失敗しないように、空のファイルを作成する
        pd.DataFrame(columns=['file', 'atom_index', 'species']).to_csv(output_csv_path, index=False)
        log(f"Created an empty outliers.csv at: {output_csv_path}")
    else:
        df_outliers = pd.DataFrame(outlier_data)
        log(f"Found {len(df_outliers)} unique outlier atoms with extrapolation. Saving details to outliers.csv")
        
        # 結果をCSVファイルに保存
        df_outliers.to_csv(output_csv_path, index=False)
        
        print("\n--- Outlier Atoms Summary ---")
        print(df_outliers.to_string())
        print("---------------------------\n")
        log(f"A detailed list of outlier atoms has been saved to: {output_csv_path}")

if __name__ == '__main__':
    main()