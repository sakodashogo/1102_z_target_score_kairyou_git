#!/usr/bin/env python3
"""
scripts/extract_key_motifs.py

外挿原子の局所環境と、訓練/テストデータ間の構造的被覆ギャップを照合し、
学習が不足している「キーモチーフ」（特定の原子間距離や結合角）を特定・スコア化して
key_motifs.json に出力するスクリプト。
"""
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict
from itertools import combinations
import argparse
from tqdm import tqdm

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config
# 既存のスクリプトから必要な関数をインポート
from scripts.analyze_environment import get_local_environment

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"

def log(message, level="INFO"):
    colors = {"INFO": GREEN, "DEBUG": CYAN, "WARN": YELLOW, "ERROR": RED}
    # tqdmと競合しないように標準エラー出力に書き出す
    tqdm.write(f"{colors.get(level, RESET)}[{level}]{RESET} {message}", file=sys.stderr)


def get_angles_for_atom(R, Z, cell, center_idx, neighbor_indices, z2element):
    """
    指定された中心原子の結合角とそのトリプレット名を計算する。
    """
    angles_by_triplet = defaultdict(list)
    center_pos = R[center_idx]
    center_species = z2element.get(int(Z[center_idx]))
    if center_species is None:
        return {}

    try:
        inv_cell = np.linalg.inv(cell)
    except np.linalg.LinAlgError:
        log("Warning: Singular cell matrix encountered. Cannot calculate MIC for angles.", level="WARN")
        return {}

    neighbor_vectors = {}
    for neighbor_idx in neighbor_indices:
        diff = R[neighbor_idx] - center_pos
        diff_mic = diff - cell @ np.round(inv_cell @ diff)
        neighbor_vectors[neighbor_idx] = diff_mic
    
    if len(neighbor_vectors) < 2:
        return {}

    for j_idx, k_idx in combinations(neighbor_vectors.keys(), 2):
        vec1 = neighbor_vectors[j_idx]
        vec2 = neighbor_vectors[k_idx]
        
        norm_v1 = np.linalg.norm(vec1)
        norm_v2 = np.linalg.norm(vec2)
        if norm_v1 < 1e-6 or norm_v2 < 1e-6:
            continue
            
        cos_angle = np.dot(vec1, vec2) / (norm_v1 * norm_v2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle) * 180.0 / np.pi

        neighbor1_species = z2element.get(int(Z[j_idx]))
        neighbor2_species = z2element.get(int(Z[k_idx]))
        if neighbor1_species is None or neighbor2_species is None: continue
        
        triplet_name = f"{'-'.join(sorted([neighbor1_species, neighbor2_species]))}-({center_species})"
        angles_by_triplet[triplet_name].append(angle)
        
    return angles_by_triplet


def main():
    parser = argparse.ArgumentParser(description="Extract key structural motifs from outlier and coverage gap analysis.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the experiment's checkpoint directory.")
    args = parser.parse_args()
    
    # --- ▼▼▼ ここに追加 ▼▼▼ ---
    log("Calculating key motif scores using the following formula:")
    log("  Score(m) = Σ_{o ∈ Outliers} Σ_{g ∈ Geometry(o)} I(g ∈ range(m)) * Difference(m)")
    log("  Where:")
    log("    m: A motif (pair/triplet and distance/angle range)")
    log("    Outliers: Set of outlier atoms from outliers.csv")
    log("    Geometry(o): Local distances/angles calculated for outlier atom o")
    log("    I(g ∈ range(m)): 1 if geometry g falls within the range of motif m, 0 otherwise")
    log("    Difference(m): The 'difference' value for motif m from coverage_gap_summary.json (how much test density exceeds train)")
    # --- ▲▲▲ 追加ここまで ▲▲▲ ---

    # --- パスの設定 ---
    outliers_csv_path = args.checkpoint_dir / "outliers.csv"
    coverage_summary_path = args.checkpoint_dir / "coverage_gap_analysis" / "coverage_gap_summary.json"
    output_json_path = args.checkpoint_dir / "key_motifs.json"

    # --- 必須ファイルの存在チェック ---
    if not outliers_csv_path.exists():
        sys.exit(log(f"Error: outliers.csv not found in '{args.checkpoint_dir}'. Please run diagnose_outliers.py first.", level="ERROR"))
    if not coverage_summary_path.exists():
        sys.exit(log(f"Error: coverage_gap_summary.json not found in '{args.checkpoint_dir}/coverage_gap_analysis'. Please run analyze_coverage_gaps.py first.", level="ERROR"))

    # --- config読み込み ---
    config_path = args.checkpoint_dir / "config_used.json"
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
    R_CUT = config_data.get('R_CUT', 7.0)
    Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}

    # --- データの読み込み ---
    log("Loading outlier data and coverage gap summary...")
    df_outliers = pd.read_csv(outliers_csv_path)
    with open(coverage_summary_path, 'r') as f:
        coverage_data = json.load(f)

    lacking_distances = coverage_data.get('rdf_gaps', [])
    lacking_angles = coverage_data.get('adf_gaps', [])
    
    distance_scores = defaultdict(float)
    angle_scores = defaultdict(float)

    log(f"Analyzing local environments of {len(df_outliers)} outlier atoms...")
    for _, outlier in tqdm(df_outliers.iterrows(), total=len(df_outliers)):
        npz_path = PROCESSED_DATA_DIR / outlier['file']
        if not npz_path.exists():
            log(f"Skipping outlier in {outlier['file']}: file not found.", level="WARN")
            continue
        
        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        outlier_atom_index = outlier['atom_index']

        # 1. 原子間距離の解析
        _, neighbor_distances = get_local_environment(R, Z, cell, outlier_atom_index, R_CUT, Z2ELEMENT)
        
        for pair_type, dist in neighbor_distances:
            for gap in lacking_distances:
                pair_name = "-".join(sorted([outlier['species'], pair_type]))
                if gap['key'] == pair_name and gap['range'][0] <= dist < gap['range'][1]:
                    distance_scores[(pair_name, tuple(gap['range']))] += gap['difference']

        # 2. 結合角の解析
        neighbor_indices = []
        try:
            inv_cell = np.linalg.inv(cell)
        except np.linalg.LinAlgError:
            log(f"Warning: Singular cell matrix for {outlier['file']}. Skipping angle analysis for this outlier.", level="WARN")
            continue

        for idx in range(len(R)):
            if idx == outlier_atom_index:
                continue
            diff = R[idx] - R[outlier_atom_index]
            diff_mic = diff - cell @ np.round(inv_cell @ diff)
            if np.linalg.norm(diff_mic) < R_CUT:
                neighbor_indices.append(idx)
        
        angles_data = get_angles_for_atom(R, Z, cell, outlier_atom_index, neighbor_indices, Z2ELEMENT)

        if angles_data:
            for triplet, angles in angles_data.items():
                for angle in angles:
                    for gap in lacking_angles:
                        if gap['key'] == triplet and gap['range'][0] <= angle < gap['range'][1]:
                            angle_scores[(triplet, tuple(gap['range']))] += gap['difference']
    
    # --- 結果の集計と出力 ---
    log("Summarizing and saving key motifs...")
    
    final_distances = []
    sorted_distances = sorted(distance_scores.items(), key=lambda item: item[1], reverse=True)
    for (pair, r), score in sorted_distances:
        final_distances.append({
            "type": "distance",
            "pair": pair,
            "range": list(r),
            "score": round(score, 4)
        })

    final_angles = []
    sorted_angles = sorted(angle_scores.items(), key=lambda item: item[1], reverse=True)
    for (triplet, r), score in sorted_angles:
        final_angles.append({
            "type": "angle",
            "triplet": triplet,
            "range": list(r),
            "score": round(score, 4)
        })
        
    # ▼▼▼【修正点】角度モチーフが抽出されなかった場合のフォールバック処理▼▼▼
    if not final_angles and lacking_angles:
        log("No angle motifs were scored from outliers. Using top 5 overall angle gaps as fallback motifs.", level="WARN")
        # `difference`でソート
        sorted_gaps = sorted(lacking_angles, key=lambda x: x.get('difference', 0), reverse=True)
        for gap in sorted_gaps[:5]:
            final_angles.append({
                "type": "angle",
                "triplet": gap['key'],
                "range": gap['range'],
                "score": round(gap['difference'] * 0.5, 4) # スコアは低めに設定しつつも意味のある値に
            })
        log(f"Added {len(final_angles)} fallback angle motifs.")


    key_motifs = {
        "target_distances": final_distances,
        "target_angles": final_angles
    }

    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(key_motifs, f, indent=2)

    log(f"Key motifs saved to: {output_json_path}")
    print("\n--- Top 5 Key Motifs (Distances) ---")
    for item in final_distances[:5]:
        print(f"  - Pair: {item['pair']}, Range: {item['range']}, Score: {item['score']:.2f}")
    
    print("\n--- Top 5 Key Motifs (Angles) ---")
    if final_angles:
        for item in final_angles[:5]:
            print(f"  - Triplet: {item['triplet']}, Range: {item['range']}, Score: {item['score']:.2f}")
    else:
        print("  - No angle motifs were extracted.")

if __name__ == '__main__':
    main()
