#!/usr/bin/env python3
"""
scripts/analyze_coverage_gaps.py

Train/Test データの構造的な被覆率を総合的に比較し、
・組成比
・配位数
・結合距離 (RDF)
・結合角 (ADF)
の観点からテストデータで頻出するが訓練データに不足している領域を特定する。

また、(任意で) テストデータのエネルギー誤差 CSV を読み込むことで、
大きな誤差を持つ構造がどの特徴と紐づいているかをサマリーレポートにまとめる。

出力:
  - coverage_gap_analysis/composition_comparison.png
  - coverage_gap_analysis/coordination_comparison.png
  - coverage_gap_analysis/rdf_gap_topK.png
  - coverage_gap_analysis/adf_gap_topK.png
  - coverage_gap_analysis/coverage_gap_report.txt
  - coverage_gap_analysis/coverage_gap_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"


def log(message: str, level: str = "INFO") -> None:
    colors = {"INFO": GREEN, "DEBUG": CYAN, "WARN": YELLOW, "ERROR": RED}
    print(f"{colors.get(level, RESET)}[{level}]{RESET} {message}")


def resolve_npz_path(processed_dir: Path, file_entry: str) -> Optional[Path]:
    """splits.json 内のエントリから実ファイルパスを推測する"""
    candidates = []
    entry_path = Path(file_entry)
    if entry_path.is_absolute():
        candidates.extend([entry_path, entry_path.with_suffix(".npz")])
    else:
        candidates.extend([
            processed_dir / file_entry,
            processed_dir / f"{file_entry}.npz",
            processed_dir / Path(file_entry).with_suffix(".npz"),
        ])

    for cand in candidates:
        if cand.exists():
            return cand
    return None


def canonical_stem(npz_path: Path) -> str:
    return npz_path.stem


def minimum_image(displacement: np.ndarray, cell: np.ndarray, cell_inv: np.ndarray) -> np.ndarray:
    fractional = cell_inv @ displacement
    fractional -= np.round(fractional)
    return cell @ fractional


@dataclass
class CompositionStats:
    fractions_df: pd.DataFrame
    per_structure: Dict[str, Dict[str, float]]


def compute_composition(
    file_list: Iterable[str],
    processed_dir: Path,
    species_list: List[str],
    z2element: Dict[int, str],
) -> CompositionStats:
    records: List[Dict[str, float]] = []
    per_structure: Dict[str, Dict[str, float]] = {}

    for file_entry in file_list:
        npz_path = resolve_npz_path(processed_dir, file_entry)
        if npz_path is None:
            log(f"Could not locate file for entry '{file_entry}'. Skipping composition calc.", level="WARN")
            continue

        data = np.load(npz_path)
        Z = data['Z']
        if Z.size == 0:
            continue

        counts = defaultdict(int)
        for z in Z:
            species = z2element.get(int(z))
            if species is not None:
                counts[species] += 1

        total = sum(counts.values())
        if total == 0:
            continue

        fractions = {sp: counts.get(sp, 0) / total for sp in species_list}
        fractions['__structure__'] = canonical_stem(npz_path)
        records.append(fractions)

        per_structure[canonical_stem(npz_path)] = {sp: fractions.get(sp, 0.0) for sp in species_list}

    if records:
        df = pd.DataFrame(records).set_index('__structure__')
    else:
        df = pd.DataFrame(columns=species_list)

    return CompositionStats(fractions_df=df, per_structure=per_structure)


@dataclass
class CoordinationStats:
    per_species_cn: Dict[str, List[float]]
    per_structure_mean_cn: Dict[str, Dict[str, float]]


def compute_coordination(
    file_list: Iterable[str],
    processed_dir: Path,
    r_cut: float,
    species_list: List[str],
    z2element: Dict[int, str],
) -> CoordinationStats:
    per_species: Dict[str, List[float]] = {sp: [] for sp in species_list}
    per_structure_mean_cn: Dict[str, Dict[str, float]] = {}

    for file_entry in file_list:
        npz_path = resolve_npz_path(processed_dir, file_entry)
        if npz_path is None:
            log(f"Could not locate file for entry '{file_entry}'. Skipping coordination calc.", level="WARN")
            continue

        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        if R.size == 0:
            continue

        cell_inv = np.linalg.inv(cell)
        per_species_structure: Dict[str, List[float]] = {sp: [] for sp in species_list}

        for i in range(len(R)):
            species_center = z2element.get(int(Z[i]))
            if species_center is None:
                continue

            coord_count = 0
            for j in range(len(R)):
                if i == j:
                    continue

                disp = R[j] - R[i]
                disp_mic = minimum_image(disp, cell, cell_inv)
                dist = np.linalg.norm(disp_mic)
                if dist < r_cut:
                    coord_count += 1

            per_species[species_center].append(coord_count)
            per_species_structure[species_center].append(coord_count)

        means = {
            sp: float(np.mean(values)) if values else float('nan')
            for sp, values in per_species_structure.items()
        }
        per_structure_mean_cn[canonical_stem(npz_path)] = means

    return CoordinationStats(per_species_cn=per_species, per_structure_mean_cn=per_structure_mean_cn)


def compute_rdf_histograms(
    file_list: Iterable[str],
    processed_dir: Path,
    z2element: Dict[int, str],
    r_max: float,
    n_bins: int,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    distances_by_pair: Dict[str, List[float]] = defaultdict(list)

    for file_entry in file_list:
        npz_path = resolve_npz_path(processed_dir, file_entry)
        if npz_path is None:
            log(f"Could not locate file for entry '{file_entry}'. Skipping RDF calc.", level="WARN")
            continue

        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        if R.size == 0:
            continue

        cell_inv = np.linalg.inv(cell)

        for i in range(len(R)):
            for j in range(i + 1, len(R)):
                species_i = z2element.get(int(Z[i]))
                species_j = z2element.get(int(Z[j]))
                if species_i is None or species_j is None:
                    continue

                disp = R[j] - R[i]
                disp_mic = minimum_image(disp, cell, cell_inv)
                dist = np.linalg.norm(disp_mic)
                if dist <= r_max:
                    pair_name = "-".join(sorted([species_i, species_j]))
                    distances_by_pair[pair_name].append(dist)

    bin_edges = np.linspace(0.0, r_max, n_bins + 1)
    histograms: Dict[str, np.ndarray] = {}

    for pair, distances in distances_by_pair.items():
        if distances:
            hist, _ = np.histogram(distances, bins=bin_edges, density=True)
        else:
            hist = np.zeros(n_bins)
        histograms[pair] = hist

    return histograms, bin_edges


def compute_adf_histograms(
    file_list: Iterable[str],
    processed_dir: Path,
    z2element: Dict[int, str],
    r_cut: float,
    n_bins: int,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    angles_by_triplet: Dict[str, List[float]] = defaultdict(list)

    for file_entry in file_list:
        npz_path = resolve_npz_path(processed_dir, file_entry)
        if npz_path is None:
            log(f"Could not locate file for entry '{file_entry}'. Skipping ADF calc.", level="WARN")
            continue

        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        if R.size == 0:
            continue

        cell_inv = np.linalg.inv(cell)

        for i in range(len(R)):
            species_center = z2element.get(int(Z[i]))
            if species_center is None:
                continue

            neighbor_vectors: Dict[int, np.ndarray] = {}
            for j in range(len(R)):
                if i == j:
                    continue

                disp = R[j] - R[i]
                disp_mic = minimum_image(disp, cell, cell_inv)
                dist = np.linalg.norm(disp_mic)
                if dist < r_cut:
                    neighbor_vectors[j] = disp_mic

            neighbor_indices = list(neighbor_vectors.keys())
            if len(neighbor_indices) < 2:
                continue

            for idx_a in range(len(neighbor_indices)):
                for idx_b in range(idx_a + 1, len(neighbor_indices)):
                    j = neighbor_indices[idx_a]
                    k = neighbor_indices[idx_b]

                    species_j = z2element.get(int(Z[j]))
                    species_k = z2element.get(int(Z[k]))
                    if species_j is None or species_k is None:
                        continue

                    vec1 = neighbor_vectors[j]
                    vec2 = neighbor_vectors[k]
                    cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                    angle_deg = np.degrees(np.arccos(cos_angle))

                    triplet = f"{'-'.join(sorted([species_j, species_k]))}-({species_center})"
                    angles_by_triplet[triplet].append(angle_deg)

    bin_edges = np.linspace(0.0, 180.0, n_bins + 1)
    histograms: Dict[str, np.ndarray] = {}

    for triplet, angles in angles_by_triplet.items():
        if angles:
            hist, _ = np.histogram(angles, bins=bin_edges, density=True)
        else:
            hist = np.zeros(n_bins)
        histograms[triplet] = hist

    return histograms, bin_edges


def summarize_composition_differences(
    train_stats: CompositionStats,
    test_stats: CompositionStats,
    threshold: float,
) -> Tuple[List[str], Dict[str, Dict[str, float]]]:
    report_lines: List[str] = []
    summary_json: Dict[str, Dict[str, float]] = {}

    if train_stats.fractions_df.empty or test_stats.fractions_df.empty:
        return report_lines, summary_json

    train_means = train_stats.fractions_df.mean(axis=0)
    test_means = test_stats.fractions_df.mean(axis=0)
    diff = (test_means - train_means).sort_values(ascending=False)

    for species, delta in diff.items():
        summary_json[species] = {
            "train_mean": float(train_means.get(species, np.nan)),
            "test_mean": float(test_means.get(species, np.nan)),
            "difference": float(delta),
        }
        if abs(delta) >= threshold:
            tendency = "higher" if delta > 0 else "lower"
            report_lines.append(
                f"  - {species}: Test fraction is {abs(delta)*100:.2f}% {tendency} than train "
                f"(train={train_means[species]*100:.2f}%, test={test_means[species]*100:.2f}%)."
            )

    return report_lines, summary_json


def summarize_coordination_differences(
    train_stats: CoordinationStats,
    test_stats: CoordinationStats,
    threshold: float,
) -> Tuple[List[str], Dict[str, Dict[str, float]]]:
    report_lines: List[str] = []
    summary_json: Dict[str, Dict[str, float]] = {}

    for species in sorted(set(train_stats.per_species_cn.keys()) | set(test_stats.per_species_cn.keys())):
        train_values = train_stats.per_species_cn.get(species, [])
        test_values = test_stats.per_species_cn.get(species, [])
        if not train_values and not test_values:
            continue

        train_mean = float(np.mean(train_values)) if train_values else float('nan')
        test_mean = float(np.mean(test_values)) if test_values else float('nan')
        delta = test_mean - train_mean

        summary_json[species] = {
            "train_mean": train_mean,
            "test_mean": test_mean,
            "difference": delta,
        }

        if not np.isnan(delta) and abs(delta) >= threshold:
            tendency = "higher" if delta > 0 else "lower"
            report_lines.append(
                f"  - {species}: Mean coordination number in test is {abs(delta):.2f} {tendency} "
                f"than train (train={train_mean:.2f}, test={test_mean:.2f})."
            )

    return report_lines, summary_json


def summarize_histogram_gaps(
    train_hist: Dict[str, np.ndarray],
    test_hist: Dict[str, np.ndarray],
    bin_edges: np.ndarray,
    threshold: float,
    quantity_label: str,
) -> Tuple[List[str], List[Dict[str, object]]]:
    lines: List[str] = []
    structured: List[Dict[str, object]] = []

    n_bins = len(bin_edges) - 1
    keys = sorted(set(train_hist.keys()) | set(test_hist.keys()))

    for key in keys:
        train_vals = train_hist.get(key, np.zeros(n_bins))
        test_vals = test_hist.get(key, np.zeros(n_bins))
        diff = test_vals - train_vals
        indices = np.where(diff > threshold)[0]

        if indices.size == 0:
            continue

        lines.append(f"  - {key}:")
        for idx in indices:
            start = bin_edges[idx]
            end = bin_edges[idx + 1]
            amount = diff[idx]
            lines.append(
                f"    - {quantity_label} Range [{start:.2f}, {end:.2f}] : Test density +{amount:.4f}"
            )
            structured.append({
                "key": key,
                "range": [float(start), float(end)],
                "difference": float(amount),
            })

    structured.sort(key=lambda x: x["difference"], reverse=True)
    return lines, structured


def plot_composition(
    output_path: Path,
    train_stats: CompositionStats,
    test_stats: CompositionStats,
) -> None:
    if train_stats.fractions_df.empty or test_stats.fractions_df.empty:
        return

    species = train_stats.fractions_df.columns.tolist()
    train_means = train_stats.fractions_df.mean(axis=0).values
    test_means = test_stats.fractions_df.mean(axis=0).values

    x = np.arange(len(species))
    width = 0.35

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, train_means, width, label='Train', color='steelblue')
    ax.bar(x + width / 2, test_means, width, label='Test', color='indianred')
    ax.set_xticks(x)
    ax.set_xticklabels(species)
    ax.set_ylabel('Mean Atomic Fraction')
    ax.set_title('Mean Composition Comparison (Train vs Test)')
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_coordination(
    output_path: Path,
    train_stats: CoordinationStats,
    test_stats: CoordinationStats,
) -> None:
    species = sorted(set(train_stats.per_species_cn.keys()) | set(test_stats.per_species_cn.keys()))
    if not species:
        return

    train_means = [np.mean(train_stats.per_species_cn.get(sp, [])) if train_stats.per_species_cn.get(sp) else np.nan for sp in species]
    train_stds = [np.std(train_stats.per_species_cn.get(sp, [])) if train_stats.per_species_cn.get(sp) else 0.0 for sp in species]
    test_means = [np.mean(test_stats.per_species_cn.get(sp, [])) if test_stats.per_species_cn.get(sp) else np.nan for sp in species]
    test_stds = [np.std(test_stats.per_species_cn.get(sp, [])) if test_stats.per_species_cn.get(sp) else 0.0 for sp in species]

    x = np.arange(len(species))
    width = 0.35

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, train_means, width, yerr=train_stds, capsize=5, label='Train', color='cornflowerblue')
    ax.bar(x + width / 2, test_means, width, yerr=test_stds, capsize=5, label='Test', color='lightcoral')
    ax.set_xticks(x)
    ax.set_xticklabels(species)
    ax.set_ylabel('Mean Coordination Number')
    ax.set_title('Coordination Number Comparison (Train vs Test)')
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_top_histogram_differences(
    output_path: Path,
    train_hist: Dict[str, np.ndarray],
    test_hist: Dict[str, np.ndarray],
    bin_edges: np.ndarray,
    title: str,
    ylabel: str,
    top_k: int = 4,
) -> None:
    keys = sorted(set(train_hist.keys()) | set(test_hist.keys()))
    if not keys:
        return

    n_bins = len(bin_edges) - 1
    diff_scores: List[Tuple[str, float]] = []
    for key in keys:
        train_vals = train_hist.get(key, np.zeros(n_bins))
        test_vals = test_hist.get(key, np.zeros(n_bins))
        diff_scores.append((key, float(np.max(test_vals - train_vals))))

    diff_scores.sort(key=lambda x: x[1], reverse=True)
    top_keys = [k for k, _ in diff_scores[:top_k] if _ > 0]
    if not top_keys:
        return

    plt.style.use('seaborn-v0_8-whitegrid')
    cols = min(top_k, 2)
    rows = int(np.ceil(len(top_keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), sharex=False)
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    axes = axes.flatten()

    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    for ax, key in zip(axes, top_keys):
        train_vals = train_hist.get(key, np.zeros(n_bins))
        test_vals = test_hist.get(key, np.zeros(n_bins))
        ax.plot(centers, train_vals, label='Train', color='navy')
        ax.plot(centers, test_vals, label='Test', color='darkorange', linestyle='--')
        ax.set_title(key)
        ax.set_xlabel('Range')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)

    fig.suptitle(title, fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def load_energy_errors(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    candidates = [col for col in df.columns if col.lower() in {"file", "filename", "structure", "structure_id"}]
    if not candidates:
        raise ValueError("Energy error CSV must contain a column named 'file' or similar.")
    file_col = candidates[0]
    df['structure'] = df[file_col].astype(str).apply(lambda x: Path(x).stem)

    true_cols = [col for col in df.columns if 'true' in col.lower() and 'energy' in col.lower()]
    pred_cols = [col for col in df.columns if 'pred' in col.lower() and 'energy' in col.lower()]
    if not true_cols or not pred_cols:
        raise ValueError("Energy error CSV must contain true/pred energy columns (e.g., true_energy_per_atom, pred_energy_per_atom).")

    true_col = true_cols[0]
    pred_col = pred_cols[0]
    df['error'] = df[pred_col] - df[true_col]
    df['abs_error'] = df['error'].abs()
    return df[['structure', true_col, pred_col, 'error', 'abs_error']]


def summarize_energy_errors(
    df_errors: pd.DataFrame,
    test_composition: CompositionStats,
    test_coordination: CoordinationStats,
    train_comp_means: Optional[pd.Series],
    train_coord_means: Optional[Dict[str, float]],
    top_k: int = 5,
) -> Tuple[List[str], List[Dict[str, object]]]:
    lines: List[str] = []
    structured: List[Dict[str, object]] = []

    if df_errors.empty:
        return lines, structured

    top_errors = df_errors.sort_values('abs_error', ascending=False).head(top_k)
    lines.append(f"  Top {len(top_errors)} highest energy error structures:")

    for _, row in top_errors.iterrows():
        structure = row['structure']
        comp = test_composition.per_structure.get(structure, {})
        coord = test_coordination.per_structure_mean_cn.get(structure, {})

        comp_diff = {}
        if train_comp_means is not None:
            for sp, frac in comp.items():
                comp_diff[sp] = float(frac - train_comp_means.get(sp, np.nan))

        coord_diff = {}
        if train_coord_means is not None:
            for sp, mean_cn in coord.items():
                base = train_coord_means.get(sp)
                coord_diff[sp] = float(mean_cn - base) if base is not None else float('nan')

        comp_str = ", ".join([f"{sp}:{frac*100:.1f}%" for sp, frac in comp.items()]) if comp else "N/A"
        coord_str = ", ".join([f"{sp}:{mean_cn:.1f}" for sp, mean_cn in coord.items() if not np.isnan(mean_cn)]) or "N/A"
        lines.append(
            f"    - {structure}: abs_error={row['abs_error']:.4f}, composition=({comp_str}), mean_CN=({coord_str})"
        )

        structured.append({
            "structure": structure,
            "abs_error": float(row['abs_error']),
            "composition": comp,
            "composition_diff": comp_diff,
            "coordination": coord,
            "coordination_diff": coord_diff,
        })

    return lines, structured


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze coverage gaps between train and test datasets.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the analysis or experiment directory containing config_used.json")
    parser.add_argument('--rdf-r-max', type=float, default=8.0, help="Maximum distance for RDF comparison (Å)")
    parser.add_argument('--rdf-bins', type=int, default=200, help="Number of bins for RDF histogram")
    parser.add_argument('--adf-bins', type=int, default=90, help="Number of bins for ADF histogram (0-180°)")
    parser.add_argument('--composition-threshold', type=float, default=0.05, help="Minimum fraction difference to report")
    parser.add_argument('--coordination-threshold', type=float, default=0.5, help="Minimum CN difference to report")
    parser.add_argument('--rdf-threshold', type=float, default=0.01, help="Minimum RDF density difference to report")
    parser.add_argument('--adf-threshold', type=float, default=0.01, help="Minimum ADF density difference to report")
    parser.add_argument('--energy-errors', type=Path, help="Optional CSV file containing per-structure energy errors")
    parser.add_argument('--top-k-diff-plots', type=int, default=4, help="Number of top gaps to visualise for RDF/ADF plots")
    parser.add_argument('--top-k-errors', type=int, default=5, help="Number of highest-error structures to summarise")
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir
    output_dir = checkpoint_dir / "coverage_gap_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = checkpoint_dir / "config_used.json"
    if not config_path.exists():
        log(f"config_used.json not found at '{config_path}'.", level="ERROR")
        sys.exit(1)

    with open(config_path, 'r') as f:
        config_data = json.load(f)

    processed_dir = Path(config_data.get('PROCESSED_DATA_DIR', hdnnp_config.PROCESSED_DATA_DIR))
    r_cut = float(config_data.get('R_CUT', hdnnp_config.R_CUT))
    species_list = config_data.get('SPECIES', list(hdnnp_config.SPECIES))
    z2element = {int(k): v for k, v in config_data.get('Z2ELEMENT', hdnnp_config.Z2ELEMENT).items()}

    splits_path = processed_dir / "splits.json"
    if not splits_path.exists():
        log(f"splits.json not found at '{splits_path}'.", level="ERROR")
        sys.exit(1)

    with open(splits_path, 'r') as f:
        splits_data = json.load(f)

    train_files = splits_data.get('train', [])
    test_files = splits_data.get('test', [])

    if not train_files or not test_files:
        log("Either train or test file list is empty. Cannot perform comparison.", level="ERROR")
        sys.exit(1)

    log("Computing composition statistics...")
    train_comp = compute_composition(train_files, processed_dir, species_list, z2element)
    test_comp = compute_composition(test_files, processed_dir, species_list, z2element)

    log("Computing coordination statistics...")
    train_coord = compute_coordination(train_files, processed_dir, r_cut, species_list, z2element)
    test_coord = compute_coordination(test_files, processed_dir, r_cut, species_list, z2element)

    rdf_r_max = min(args.rdf_r_max, r_cut) if args.rdf_r_max > 0 else r_cut
    log(f"Computing RDF histograms up to {rdf_r_max:.2f} Å ...")
    train_rdf, rdf_bins = compute_rdf_histograms(train_files, processed_dir, z2element, rdf_r_max, args.rdf_bins)
    test_rdf, _ = compute_rdf_histograms(test_files, processed_dir, z2element, rdf_r_max, args.rdf_bins)

    log("Computing ADF histograms...")
    train_adf, adf_bins = compute_adf_histograms(train_files, processed_dir, z2element, r_cut, args.adf_bins)
    test_adf, _ = compute_adf_histograms(test_files, processed_dir, z2element, r_cut, args.adf_bins)

    # --- Plotting ---
    log("Generating plots...")
    plot_composition(output_dir / "composition_comparison.png", train_comp, test_comp)
    plot_coordination(output_dir / "coordination_comparison.png", train_coord, test_coord)
    plot_top_histogram_differences(
        output_dir / "rdf_gap_topK.png",
        train_rdf,
        test_rdf,
        rdf_bins,
        title="Top RDF Gaps (Test vs Train)",
        ylabel='g(r)',
        top_k=args.top_k_diff_plots,
    )
    plot_top_histogram_differences(
        output_dir / "adf_gap_topK.png",
        train_adf,
        test_adf,
        adf_bins,
        title="Top ADF Gaps (Test vs Train)",
        ylabel='Probability Density',
        top_k=args.top_k_diff_plots,
    )

    # --- Summaries ---
    report_lines: List[str] = []
    summary_json: Dict[str, object] = {}

    report_lines.append("= Coverage Gap Analysis Report =")
    report_lines.append("")
    report_lines.append(f"Train structures: {len(train_comp.fractions_df)}")
    report_lines.append(f"Test structures : {len(test_comp.fractions_df)}")
    report_lines.append("")

    report_lines.append("[Composition Differences]")
    comp_lines, comp_json = summarize_composition_differences(train_comp, test_comp, args.composition_threshold)
    report_lines.extend(comp_lines or ["  - No significant composition differences above threshold."])
    summary_json['composition'] = comp_json
    report_lines.append("")

    report_lines.append("[Coordination Number Differences]")
    coord_lines, coord_json = summarize_coordination_differences(train_coord, test_coord, args.coordination_threshold)
    report_lines.extend(coord_lines or ["  - No significant coordination differences above threshold."])
    summary_json['coordination'] = coord_json
    report_lines.append("")

    report_lines.append("[RDF Gaps (Test > Train)]")
    rdf_lines, rdf_structured = summarize_histogram_gaps(train_rdf, test_rdf, rdf_bins, args.rdf_threshold, "Distance (Å)")
    report_lines.extend(rdf_lines or ["  - No significant RDF gaps above threshold."])
    summary_json['rdf_gaps'] = rdf_structured
    report_lines.append("")

    report_lines.append("[ADF Gaps (Test > Train)]")
    adf_lines, adf_structured = summarize_histogram_gaps(train_adf, test_adf, adf_bins, args.adf_threshold, "Angle (deg)")
    report_lines.extend(adf_lines or ["  - No significant ADF gaps above threshold."])
    summary_json['adf_gaps'] = adf_structured
    report_lines.append("")

    if args.energy_errors:
        try:
            log(f"Loading energy errors from {args.energy_errors} ...")
            df_errors = load_energy_errors(args.energy_errors)
            train_comp_means = train_comp.fractions_df.mean(axis=0) if not train_comp.fractions_df.empty else None
            train_coord_means = {
                sp: float(np.mean(vals)) if vals else None
                for sp, vals in train_coord.per_species_cn.items()
            }
            energy_lines, energy_structured = summarize_energy_errors(
                df_errors,
                test_comp,
                test_coord,
                train_comp_means,
                train_coord_means,
                top_k=args.top_k_errors,
            )
            report_lines.append("[High Energy Error Structures]")
            report_lines.extend(energy_lines or ["  - No energy error entries or all zero."])
            report_lines.append("")
            summary_json['energy_errors'] = energy_structured
        except Exception as exc:  # pragma: no cover - graceful fallback
            log(f"Failed to integrate energy errors: {exc}", level="WARN")
            summary_json['energy_errors'] = {
                "error": str(exc)
            }

    report_path = output_dir / "coverage_gap_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))

    json_path = output_dir / "coverage_gap_summary.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary_json, f, indent=2)

    log(f"Coverage gap analysis completed. Results saved to: {output_dir}")


if __name__ == '__main__':
    main()