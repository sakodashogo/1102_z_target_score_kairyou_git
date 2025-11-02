#!/usr/bin/env python3
"""
scripts/design_surrogate_structures.py

外挿原子の局所環境と、訓練/テストデータ間の構造的被覆ギャップを照合し、
学習が不足している「キーモチーフ」（特定の原子間距離や結合角）を特定・スコア化して
key_motifs.json に出力するスクリプト。
候補構造を生成し、キーモチーフの再現度に基づいてスコアリングを行い、
最もスコアの高い構造をDFT計算候補としてPOSCAR形式で出力する。
"""
import sys
import json
from pathlib import Path
import argparse
import numpy as np
from itertools import combinations, product, permutations
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set, Any
from tqdm import tqdm
import random
import io
import traceback
import math 
import os 
from multiprocessing import Pool, cpu_count

# --- ASE (Atomic Simulation Environment) のインポート ---
try:
    from ase import Atoms
    from ase.build import bulk, surface, molecule, make_supercell, fcc111, bcc111, add_adsorbate, add_vacuum, stack
    from ase.spacegroup import crystal as ase_crystal
    from ase.io import read, write
    # ▼▼▼ 以下の2行は score_structure で必要です ▼▼▼
    from ase.data import covalent_radii, atomic_numbers, reference_states 
    from ase.calculators.lj import LennardJones
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
    from ase.lattice.cubic import BodyCenteredCubic, FaceCenteredCubic, SimpleCubic
    from ase.lattice.hexagonal import HexagonalClosedPacked
    try:
        from ase.build.supercells import make_supercell as ase_make_supercell 
        from ase.build import find_optimal_cell_shape 
    except ImportError:
        ase_make_supercell = make_supercell 
        find_optimal_cell_shape = None
        # print("Note: Advanced supercell functions (for SQS) might require newer ASE versions.", file=sys.stderr)

except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)


# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"

# log関数 (tqdm.write を使用)
def log(message, level="INFO", file_handle=None):
    colors = {"INFO": GREEN, "WARN": YELLOW, "ERROR": RED, "DEBUG": CYAN}
    log_entry = f"{colors.get(level, RESET)}[{level}]{RESET} {message}"
    # multiprocessing環境下では標準エラー出力への書き込みが安全
    tqdm.write(log_entry, file=sys.stderr)
    if file_handle:
        plain_message = f"[{level}] {message}"
        file_handle.write(plain_message + '\n')

# --- ヘルパー関数 ---

def get_geometry_from_atoms(atoms: Atoms) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """構造内の原子間距離と結合角を計算する"""
    distances = defaultdict(list)
    angles = defaultdict(list)
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)

    # 距離の計算
    all_dists = atoms.get_all_distances(mic=True)
    for i, j in combinations(range(n_atoms), 2):
        pair_name = "-".join(sorted([symbols[i], symbols[j]]))
        distances[pair_name].append(all_dists[i, j])

    # 角度の計算
    for j in range(n_atoms): # 中心原子 j
        neighbors = [i for i in range(n_atoms) if i != j]
        if len(neighbors) < 2:
            continue
        # 中心原子 j からの距離で近傍原子をソート
        neighbor_indices_with_dist = []
        for i in neighbors:
            dist_vec = atoms.positions[i] - atoms.positions[j]
            # MIC (Minimum Image Convention) を適用
            dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
            neighbor_indices_with_dist.append((i, np.linalg.norm(dist_vec)))

        neighbor_indices_with_dist.sort(key=lambda x: x[1])
        # 角度計算の対象とする近傍原子を絞る (ここでは近接10原子)
        nearby_neighbors = [idx for idx, dist in neighbor_indices_with_dist[:10]]

        if len(nearby_neighbors) < 2:
            continue

        # 近傍原子ペア (i_idx, k_idx) について角度を計算
        for i_idx, k_idx in combinations(nearby_neighbors, 2):
            try:
                # get_angle は MIC を考慮してくれる
                angle = atoms.get_angle(i_idx, j, k_idx, mic=True)
                center_species = symbols[j]
                neighbor_species = sorted([symbols[i_idx], symbols[k_idx]])
                triplet_name = f"{'-'.join(neighbor_species)}-({center_species})"
                angles[triplet_name].append(angle)
            except Exception as e_angle:
                # log(f"DEBUG: Could not calculate angle for triplet {i_idx}-{j}-{k_idx}: {e_angle}", "DEBUG")
                continue # エラーが出ても処理を続ける
    return distances, angles

# --- ▼▼▼ 修正版の score_structure 関数 ▼▼▼ ---
def score_structure(atoms: Atoms, target_motifs: dict, structure_name: str) -> float:
    """与えられた構造がターゲットモチーフをどの程度再現しているかスコアリングする (順位重み付けあり)"""
    if len(atoms) == 0:
        return 0.0

    distances, angles = get_geometry_from_atoms(atoms)
    score = 0.0
    min_dist_penalty = 0.0
    close_pairs_info = [] # デバッグ用

    # 原子間距離が近すぎる場合のペナルティ
    all_dists = atoms.get_all_distances(mic=True)
    symbols = atoms.get_chemical_symbols()
    for i, j in combinations(range(len(atoms)), 2):
        # 共有結合半径の合計の85%より近い場合にペナルティ
        min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.85
        if all_dists[i, j] < min_allowed_dist:
            penalty_value = 50 * (min_allowed_dist - all_dists[i, j])**2 # 距離差の二乗に比例したペナルティ
            min_dist_penalty += penalty_value
            # close_pairs_info.append(f"  - Atoms {i}({symbols[i]})-{j}({symbols[j]}): dist={all_dists[i, j]:.3f}Å < {min_allowed_dist:.3f}Å (Penalty: {-penalty_value:.2f})")

    # ペナルティをスコアから引く
    score -= min_dist_penalty
    # multiprocessing下でのログ出力は難しいのでコメントアウト
    # if min_dist_penalty > 0:
    #     penalty_msg = f"Applying penalty {-min_dist_penalty:.2f} for close atoms in structure '{structure_name}'"
    #     # log(penalty_msg, level="DEBUG")

    motifs_found_count = 0
    motif_contributions = [] # デバッグ用

    # ターゲット距離モチーフのマッチング (ランキングで重み付け)
    target_distances = target_motifs.get("target_distances", [])
    num_dist_motifs = len(target_distances)
    # ゼロ除算を避ける
    if num_dist_motifs == 0: 
        num_dist_motifs = 1 

    # enumerate を使ってインデックス(順位)を取得
    for rank, motif in enumerate(target_distances):
        pair = motif["pair"]
        pair_range = motif["range"]
        motif_score = motif["score"] # key_motifs.json由来のスコア

        # 構造に含まれる距離のうち、モチーフの範囲内にあるものの数をカウント
        count = sum(1 for d in distances.get(pair, []) if pair_range[0] <= d < pair_range[1])
        if count > 0:
            # 順位に基づく重みを計算 (線形減衰: 1.0 -> 0.0)
            # rank 0 (1位) -> weight = (N - 0) / N = 1.0
            # rank N-1 (最下位) -> weight = (N - (N-1)) / N = 1/N (ほぼ0)
            rank_weight = (num_dist_motifs - rank) / num_dist_motifs
            
            # 最終的な貢献度 = 元のスコア * 構造内での出現回数 * 順位重み
            contribution = motif_score * count * rank_weight
            score += contribution
            
            # motif_contributions.append(f"  - Dist '{pair}' [rank={rank}, weight={rank_weight:.2f}]: count={count}, score_contrib={contribution:+.2f}")
            motifs_found_count += 1

    # ターゲット角度モチーフのマッチング (ランキングで重み付け)
    target_angles = target_motifs.get("target_angles", [])
    num_angle_motifs = len(target_angles)
    # ゼロ除算を避ける
    if num_angle_motifs == 0: 
        num_angle_motifs = 1

    # enumerate を使ってインデックス(順位)を取得
    for rank, motif in enumerate(target_angles):
        triplet = motif["triplet"]
        angle_range = motif["range"]
        motif_score = motif["score"] # key_motifs.json由来のスコア

        # 構造に含まれる角度のうち、モチーフの範囲内にあるものの数をカウント
        count = sum(1 for a in angles.get(triplet, []) if angle_range[0] <= a < angle_range[1])
        if count > 0:
            # 順位に基づく重みを計算 (線形減衰: 1.0 -> 0.0)
            rank_weight = (num_angle_motifs - rank) / num_angle_motifs
            
            # 最終的な貢献度 = 元のスコア * 構造内での出現回数 * 順位重み
            contribution = motif_score * count * rank_weight
            score += contribution

            # motif_contributions.append(f"  - Angle '{triplet}' [rank={rank}, weight={rank_weight:.2f}]: count={count}, score_contrib={contribution:+.2f}")
            motifs_found_count += 1

    # デバッグ用ログ（並列処理中は出力されないことが多い）
    # if motifs_found_count > 0 and motif_contributions:
    #     log_prefix = f"Motif contributions for '{structure_name}' (found {motifs_found_count} types)"
    #     log(log_prefix + f", Final Score={score:.4f}:", level="DEBUG")
    #     for contrib_line in motif_contributions:
    #          log(contrib_line, level="DEBUG")

    return score
# --- ▲▲▲ 修正版の score_structure 関数ここまで ▲▲▲ ---

def get_covalent_radius(symbol: str) -> float:
    """元素記号に対応する共有結合半径を返す（見つからない場合はデフォルト値）"""
    try: return covalent_radii[atomic_numbers[symbol]]
    except (KeyError, IndexError): return 1.2 # Default radius if not found

def build_cluster_from_motifs(top_motifs: List[Dict], box_size: float = 20.0, max_atoms: int = 50) -> Tuple[Atoms, str]:
    """スコア上位のモチーフから直接クラスター構造を構築する"""
    log("Building cluster directly from top motifs...", level="INFO")
    if not top_motifs: raise ValueError("Top motifs list is empty.")

    atoms = Atoms(cell=[box_size, box_size, box_size], pbc=True)
    name_parts = []
    added_motif_identifiers = set() # 同じモチーフ range を複数回追加しないように

    # 1. 最初のモチーフを配置
    initial_motif = top_motifs[0]
    motif_id = f"{initial_motif['type']}_{initial_motif.get('pair', initial_motif.get('triplet'))}_{initial_motif['range'][0]:.2f}_{initial_motif['range'][1]:.2f}"
    if initial_motif['type'] == 'distance':
        pair = initial_motif["pair"]; dist = np.mean(initial_motif["range"]); el1, el2 = pair.split('-')
        atoms.extend(Atoms([el1, el2], positions=[(0, 0, 0), (dist, 0, 0)])); name_parts.append(f"{pair}_d{dist:.2f}")
        added_motif_identifiers.add(motif_id)
    elif initial_motif['type'] == 'angle':
        triplet_str = initial_motif["triplet"]; angle_deg = np.mean(initial_motif["range"]); angle_rad = np.deg2rad(angle_deg)
        parts = triplet_str.replace('(', '').replace(')', '').split('-'); center_el = parts[-1]; neighbor_els = sorted(parts[:-1])
        # 結合距離は共有結合半径の合計で近似
        d = np.mean([get_covalent_radius(s) for s in [center_el] + neighbor_els]) * 2.0
        pos1 = [d, 0, 0]; pos2 = [d * np.cos(angle_rad), d * np.sin(angle_rad), 0]
        atoms.extend(Atoms([neighbor_els[0], center_el, neighbor_els[1]], positions=[pos1, (0, 0, 0), pos2])); name_parts.append(f"{triplet_str}_a{angle_deg:.1f}")
        added_motif_identifiers.add(motif_id)
    atoms.center(about=(box_size/2, box_size/2, box_size/2)) # セル中心に移動

    # 2. 残りのモチーフを既存原子に接続するように配置 (試行回数制限あり)
    num_placement_attempts = 100 # モチーフごとの配置試行回数
    added_count = 0
    for motif in top_motifs[1:]:
        if len(atoms) >= max_atoms: break # 最大原子数に達したら終了
        motif_id = f"{motif['type']}_{motif.get('pair', motif.get('triplet'))}_{motif['range'][0]:.2f}_{motif['range'][1]:.2f}"
        if motif_id in added_motif_identifiers: continue # 同じモチーフは追加しない

        added_this_motif = False
        for _ in range(num_placement_attempts):
            if not len(atoms): continue
            # 既存原子をランダムにアンカーとして選択
            anchor_idx = np.random.randint(len(atoms)); anchor_symbol = atoms.get_chemical_symbols()[anchor_idx]
            anchor_pos = atoms.positions[anchor_idx]
            pos_to_add, new_atom_symbol = None, None

            try:
                # --- 新規原子の位置を計算 ---
                if motif['type'] == 'distance':
                    pair_elements = motif['pair'].split('-'); target_dist = np.mean(motif['range'])
                    if anchor_symbol == pair_elements[0]: new_atom_symbol = pair_elements[1]
                    elif anchor_symbol == pair_elements[1]: new_atom_symbol = pair_elements[0]
                    else: continue # アンカーがモチーフと不一致
                    # ランダムな方向に配置
                    rand_vec = np.random.randn(3); norm = np.linalg.norm(rand_vec)
                    if norm < 1e-6: continue
                    rand_vec /= norm
                    pos_to_add = anchor_pos + rand_vec * target_dist

                elif motif['type'] == 'angle':
                    triplet_parts = motif['triplet'].replace('(', '').replace(')', '').split('-'); center_el = triplet_parts[-1]; neighbor_els = sorted(triplet_parts[:-1])
                    target_angle_rad = np.deg2rad(np.mean(motif['range']))

                    if anchor_symbol != center_el: continue # アンカーは中心原子である必要あり

                    # アンカーの近傍からモチーフに合う既存原子を探す
                    potential_neighbors = []
                    current_symbols = atoms.get_chemical_symbols()
                    for i in range(len(atoms)):
                        if i == anchor_idx: continue
                        dist_vec = atoms.positions[i] - anchor_pos
                        dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell # MIC
                        cutoff_dist = (get_covalent_radius(anchor_symbol) + get_covalent_radius(current_symbols[i])) * 1.5 # 緩めのカットオフ
                        if np.linalg.norm(dist_vec) < cutoff_dist and current_symbols[i] in neighbor_els:
                             potential_neighbors.append(i)

                    if not potential_neighbors: continue # 適切な既存近傍が見つからない
                    neighbor_idx = random.choice(potential_neighbors); neighbor_symbol = current_symbols[neighbor_idx]
                    # 追加する原子の元素記号を決定
                    new_atom_symbol = next((s for s in neighbor_els if s != neighbor_symbol), neighbor_els[0])

                    # 新規原子の位置を計算
                    v1 = atoms.positions[neighbor_idx] - anchor_pos # 既存近傍へのベクトル
                    v1 -= atoms.cell.scaled_positions(v1).round() @ atoms.cell # MIC
                    norm_v1 = np.linalg.norm(v1)
                    if norm_v1 < 1e-6: continue

                    # v1に直交するランダムベクトルを作成
                    v_perp = np.random.randn(3)
                    v_perp -= v_perp.dot(v1 / norm_v1) * (v1 / norm_v1) # 直交化
                    norm_v_perp = np.linalg.norm(v_perp)
                    if norm_v_perp < 1e-6: continue
                    v_perp /= norm_v_perp

                    target_dist_new = (get_covalent_radius(anchor_symbol) + get_covalent_radius(new_atom_symbol)) # 新規原子までの距離
                    # 新規ベクトル方向を計算
                    v_new_dir = (v1 / norm_v1) * np.cos(target_angle_rad) + v_perp * np.sin(target_angle_rad)
                    v_new = target_dist_new * v_new_dir
                    pos_to_add = anchor_pos + v_new

            except Exception as e_pos:
                 log(f"DEBUG: Error calculating position for motif {motif_id}: {e_pos}", level="DEBUG")
                 continue

            # --- 配置位置が妥当かチェック (既存原子に近すぎないか) ---
            if pos_to_add is not None and new_atom_symbol is not None:
                too_close = False; min_dist_allowed_factor = 0.80
                for existing_idx, existing_pos in enumerate(atoms.positions):
                    dist_vec = pos_to_add - existing_pos
                    dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell # MIC
                    dist_sq = np.dot(dist_vec, dist_vec)
                    min_r1 = get_covalent_radius(new_atom_symbol); min_r2 = get_covalent_radius(atoms.get_chemical_symbols()[existing_idx])
                    min_dist_allowed = (min_r1 + min_r2) * min_dist_allowed_factor
                    if dist_sq < min_dist_allowed**2:
                        too_close = True; break
                if not too_close:
                    atoms.append(new_atom_symbol); atoms.positions[-1] = pos_to_add % np.diag(atoms.cell) # 原子追加、座標をセル内にラップ
                    added_this_motif = True; break # 配置成功
        if added_this_motif:
            name_parts.append(motif.get('pair', motif.get('triplet')).replace('(','').replace(')',''))
            added_motif_identifiers.add(motif_id); added_count += 1

    log(f"Added {added_count} unique motifs to the initial cluster. Total atoms: {len(atoms)}", level="INFO")
    # 構造名を作成
    unique_name_parts = []; seen_parts = set()
    for part in name_parts:
        if part not in seen_parts: unique_name_parts.append(part); seen_parts.add(part)
    name = "cluster_from_" + "_".join(unique_name_parts[:4]) # 名前が長くなりすぎないように制限

    # オプション: LJポテンシャルで簡易緩和
    if len(atoms) > 1:
        try:
            atoms.calc = LennardJones()
            opt = BFGS(atoms, logfile=None)
            opt.run(fmax=1.0, steps=10)
        except Exception as e_lj_cluster:
            log(f"WARN: LJ pre-relaxation failed for cluster {name}: {e_lj_cluster}", level="WARN")

    return atoms, name


# === 構造生成関数 ===
# (内容は前の回答と同じなので省略)
def generate_elemental_candidates(species_list: List[str]):
    """1) 元素金属・単体の代表相"""
    # ... (省略) ...
    crystal_structures = ['fcc', 'bcc', 'hcp', 'sc', 'diamond']
    elemental_phases = {}
    crystal_structures_to_try = set(crystal_structures) # Use a set for efficient addition

    for el in species_list:
        try:
            num = atomic_numbers[el]
            if num in reference_states:
                ref = reference_states[num]
                if ref and ref.get('symmetry'):
                    phase_name = ref['symmetry'].lower()
                    elemental_phases[el] = phase_name
                    # Add potentially valid structures if known to ASE bulk or ase_crystal
                    if phase_name in ['graphite', 'a7', 'a10']: # Add specific known names
                        crystal_structures_to_try.add(phase_name)
            else:
                ref = None
        except KeyError:
             log(f"DEBUG: Element '{el}' not found in ase.data.atomic_numbers or reference_states.", level="DEBUG")
             continue # Skip element if basic data missing


    lattice_constants = np.linspace(2.5, 6.0, 10)
    log("Generating 1-component candidates (Elemental Phases)...", level="DEBUG")

    for crystal_structure_name, element, a in product(crystal_structures_to_try, species_list, lattice_constants):
        try:
            atoms = None
            name_suffix = f"{element}_{crystal_structure_name}_a{a:.2f}"
            log(f"DEBUG: Trying elemental: {name_suffix}", level="DEBUG")
            if crystal_structure_name == 'hcp':
                for ca_ratio in [1.587, 1.633, 1.8]:
                    try:
                        atoms = bulk(element, 'hcp', a=a, c=a*ca_ratio)
                        hcp_name = f"{element}_hcp_a{a:.2f}_ca{ca_ratio:.3f}"
                        if atoms:
                            yield atoms, hcp_name
                            log(f"DEBUG: Successfully generated elemental: {hcp_name}", level="DEBUG")
                    except Exception as e_hcp:
                         log(f"WARN: Failed generating hcp {element} a={a:.2f}, ca={ca_ratio:.3f}: {e_hcp}", level="WARN")
            elif crystal_structure_name == 'a7':
                 try:
                    # Create generic A7 structure (like Arsenic)
                    atoms = ase_crystal('As', basis=[(0.226, 0.226, 0.226)], spacegroup=166,
                                    cellpar=[4.13, 4.13, 4.13, 58.0, 58.0, 58.0])
                    # Set the correct element and scale
                    atoms.set_chemical_symbols([element] * len(atoms))
                    atoms.set_cell(atoms.cell * (a/4.13), scale_atoms=True)
                    a7_name = f"{element}_A7_scaled_a{a:.2f}"
                    yield atoms, a7_name
                    log(f"DEBUG: Successfully generated elemental A7: {a7_name}", level="DEBUG")
                 except Exception as e_a7:
                    log(f"WARN: Failed generating A7 {element} scaled_a={a:.2f}: {e_a7}\n{traceback.format_exc()}", level="WARN")
            elif crystal_structure_name == 'a10': # Example for Hg structure type (can apply to others)
                try:
                    atoms = ase_crystal(element, basis=[(0, 0.75, 0.125)], spacegroup=141, # I4_1/amd
                                    cellpar=[a, a, a*0.546, 90, 90, 90]) # Using a typical c/a ratio
                    a10_name = f"{element}_A10_a{a:.2f}"
                    yield atoms, a10_name
                    log(f"DEBUG: Successfully generated elemental A10: {a10_name}", level="DEBUG")
                except Exception as e_a10:
                    log(f"WARN: Failed generating A10 {element} a={a:.2f}: {e_a10}\n{traceback.format_exc()}", level="WARN")
            else: # fcc, bcc, sc, diamond, graphite, etc.
                # Determine if cubic argument is needed
                is_cubic_structure = crystal_structure_name in ['fcc','bcc','sc','diamond']
                atoms = bulk(element, crystalstructure=crystal_structure_name, a=a, cubic=is_cubic_structure)
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated elemental: {name_suffix}", level="DEBUG")
        except Exception as e:
            # Catch potential errors if bulk doesn't recognize a name added from reference_states
            log(f"WARN: Failed generating elemental {element} {crystal_structure_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue
# ... (generate_simple_prototype_candidates など他の生成関数も省略せずにここに入れる) ...
def generate_simple_prototype_candidates(species_list: List[str]):
    """2) 単純原型構造 (二元系中心)"""
    lattice_constants = np.linspace(3.0, 7.0, 10)
    log("Generating 2-component candidates (Simple Prototypes)...", level="DEBUG")
    if len(species_list) < 2: return

    prototypes_11 = {'rocksalt': True, 'cscl': True, 'zincblende': True, 'wurtzite': False}
    crystal_code_nias = 'B81' # Code for NiAs
    crystal_code_rutile = 'C4' # Code for Rutile
    crystal_code_corundum = 'D51' # Code for Corundum

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        # 1:1 化学量論
        for crystal_name, is_cubic in prototypes_11.items():
            try:
                atoms = None
                formula = f'{el1}{el2}'
                name_suffix = f"{formula}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name}): {name_suffix}", level="DEBUG")

                if crystal_name == 'wurtzite':
                    ideal_ca_ratio = np.sqrt(8.0/3.0) # Approx 1.633
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, c=a*ideal_ca_ratio)
                else:
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, cubic=is_cubic)

                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                    # Also try reversed stoichiometry for non-CsCl types
                    if crystal_name != 'cscl':
                         atoms_rev = atoms.copy()
                         atoms_rev.set_chemical_symbols([el2 if s==el1 else el1 for s in atoms.get_chemical_symbols()])
                         name_rev = f"{el2}{el1}_{crystal_name}_a{a:.2f}"
                         log(f"DEBUG: Trying prototype 1:1 ({crystal_name}) (reversed): {name_rev}", level="DEBUG")
                         yield atoms_rev, name_rev
                         log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}' for {formula}. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue # Continue to next prototype or element pair

        # --- NiAs (B81) structure using ase_crystal ---
        crystal_name_orig = 'NiAs'
        try:
            ca_ratio_nias = 1.3 # Approximate c/a ratio for NiAs structure
            name_suffix = f"{el1}{el2}_{crystal_code_nias}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
            atoms = ase_crystal([el1, el2], # Define elements
                                basis=[(0, 0, 0), (1/3, 2/3, 1/4)], # Wyckoff 2a, 2c
                                spacegroup=194, # P6_3/mmc
                                cellpar=[a, a, a * ca_ratio_nias, 90, 90, 120],
                                onduplicates='warn') # Primitive cell has 2 atoms
            # The conventional cell might have 4 atoms if ASE uses it. Adjust symbols accordingly.
            if len(atoms) == 4: atoms.set_chemical_symbols([el1, el1, el2, el2]) # Assuming conventional cell
            elif len(atoms) == 2: atoms.set_chemical_symbols([el1, el2]) # Assuming primitive cell
            else: atoms = None # Unexpected number of atoms

            if atoms:
                yield atoms, name_suffix
                log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                # Also try reversed stoichiometry
                name_rev = f"{el2}{el1}_{crystal_code_nias}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal) (reversed): {name_rev}", level="DEBUG")
                atoms_rev = atoms.copy()
                if len(atoms_rev)==4: atoms_rev.set_chemical_symbols([el2, el2, el1, el1])
                elif len(atoms_rev)==2: atoms_rev.set_chemical_symbols([el2, el1])
                yield atoms_rev, name_rev
                log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_nias} ({crystal_name_orig}) {el1}{el2} a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")

        # 1:2 or 2:1 化学量論
        prototypes_12 = ['fluorite'] # Only Fluorite reliably works with bulk by name

        for crystal_name in prototypes_12:
            try:
                # A B2 (e.g., CaF2 structure type)
                stoich = f'{el1}{el2}2'
                name_suffix = f"{stoich}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:2 ({crystal_name}): {name_suffix}", level="DEBUG")
                atoms = bulk(stoich, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

                # A2 B (Anti-Fluorite, e.g., Li2O structure type)
                stoich_rev = f'{el2}{el1}2' # Note the element order swap
                name_suffix_rev = f"{stoich_rev}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name}): {name_suffix_rev}", level="DEBUG")
                atoms_rev = bulk(stoich_rev, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms_rev:
                    yield atoms_rev, name_suffix_rev
                    log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}'. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue # Continue to next prototype or pair

        # --- Rutile (C4) structure using ase_crystal ---
        crystal_name_orig = 'Rutile'
        try:
            ca_ratio_rutile = 0.644 # Typical c/a ratio for Rutile
            rutile_x = 0.305 # Wyckoff 4f internal parameter x

            # A B2 (el1=A, el2=B, e.g., TiO2)
            stoich = f'{el1}{el2}2'
            name_suffix = f"{stoich}_{crystal_code_rutile}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 1:2 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
            atoms = ase_crystal([el1, el2], # Define elements
                                basis=[(0, 0, 0), (rutile_x, rutile_x, 0)], # Wyckoff 2a, 4f
                                spacegroup=136, # P4_2/mnm
                                cellpar=[a, a, a * ca_ratio_rutile, 90, 90, 90],
                                onduplicates='warn')
            # ASE typically generates 6 atoms for the conventional cell
            if len(atoms) == 6:
                # Assign symbols based on Wyckoff positions (2a for el1, 4f for el2)
                symbols_ordered = [''] * 6
                pos = atoms.get_scaled_positions()
                site_2a_found = 0
                site_4f_found = 0
                for i in range(6):
                    # Check for 2a sites (0,0,0) and (0.5,0.5,0.5)
                    if np.allclose(pos[i], [0,0,0], atol=0.01) or np.allclose(pos[i], [0.5,0.5,0.5], atol=0.01):
                        symbols_ordered[i] = el1; site_2a_found += 1
                    # Check for 4f sites based on z-coordinate (approx 0 or 0.5)
                    elif np.isclose(pos[i][2], 0, atol=0.01) or np.isclose(pos[i][2], 0.5, atol=0.01):
                        symbols_ordered[i] = el2; site_4f_found += 1
                # If assignment looks correct, apply it; otherwise, use default
                if site_2a_found == 2 and site_4f_found == 4 and all(symbols_ordered):
                     atoms.set_chemical_symbols(symbols_ordered)
                else: atoms.set_chemical_symbols([el1]*2 + [el2]*4) # Default assignment
            else: atoms = None # Unexpected number of atoms

            if atoms:
                yield atoms, name_suffix
                log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

            # A2 B (el2=A, el1=B, Anti-Rutile)
            stoich_rev = f'{el2}{el1}2'
            name_suffix_rev = f"{stoich_rev}_{crystal_code_rutile}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name_orig} via ase_crystal): {name_suffix_rev}", level="DEBUG")
            if atoms: # Reuse structure if first one was created
                atoms_rev = atoms.copy()
                # Swap symbols based on the previously determined order
                symbols_rev_ordered = [el2 if s == el1 else el1 for s in atoms.get_chemical_symbols()]
                atoms_rev.set_chemical_symbols(symbols_rev_ordered)
                yield atoms_rev, name_suffix_rev
                log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")

        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_rutile} ({crystal_name_orig}) {el1}{el2}2/{el2}{el1}2 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")


        # --- Corundum (D51) structure using ase_crystal ---
        crystal_name_orig = 'Corundum'
        try:
             ca_ratio_corundum = 2.7 # Approximate c/a ratio for hexagonal setting
             # A2 B3 (el1=A, el2=B, e.g., Al2O3)
             stoich = f'{el1}2{el2}3'
             name_suffix = f"{stoich}_{crystal_code_corundum}_a{a:.2f}"
             log(f"DEBUG: Trying prototype 2:3 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
             # Wyckoff 12c (Al) and 18e (O) in R-3c (No. 167)
             # Using basis vectors from Materials Project for Al2O3 mp-1143
             basis_atoms = [(0, 0, 0.352), # Wyckoff 12c position representative
                            (0.306, 0, 0.25)] # Wyckoff 18e position representative
             atoms = ase_crystal([el1, el2], # Define elements
                                basis=basis_atoms,
                                spacegroup=167, # R-3c
                                cellpar=[a, a, a * ca_ratio_corundum, 90, 90, 120], # Hexagonal cell parameters
                                onduplicates='warn')

             # Conventional hexagonal cell should have 30 atoms (12 el1, 18 el2)
             if len(atoms) == 30: atoms.set_chemical_symbols([el1]*12 + [el2]*18)
             else: atoms = None # Unexpected atom count

             if atoms:
                 yield atoms, name_suffix
                 log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

             # A3 B2 (Anti-Corundum?) - Less common, skipping generation for now
             # stoich_rev = f'{el2}2{el1}3'

        except Exception as e:
             log(f"WARN: Failed generating prototype {crystal_code_corundum} ({crystal_name_orig}) {el1}2{el2}3 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")
             pass # Continue if this specific type fails

def generate_intermetallic_candidates(species_list: List[str]):
    """3) 金属間化合物の規則相・ホイスラー群""" # Docstring updated
    lattice_constants = np.linspace(3.5, 6.5, 8)
    log("Generating candidates (Intermetallics, Heuslers)...", level="DEBUG") # Log message updated

    # L10, L12 (二元系)
    if len(species_list) >= 2:
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
            # L10
            try:
                name = f"{el1}{el2}_L10_a{a:.2f}"
                log(f"DEBUG: Trying L10: {name}", level="DEBUG")
                atoms = bulk(f'{el1}{el2}', 'L10', a=a)
                if atoms and len(atoms) > 0:
                    yield atoms, name
                    log(f"DEBUG: Successfully generated L10: {name}", level="DEBUG")
            except Exception as e: log(f"WARN: Failed generating L10 {el1}{el2} a={a:.2f}: {e}", level="WARN")

            # L12 (A3B)
            try:
                name = f"{el1}3{el2}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12 A3B: {name}", level="DEBUG")
                atoms1 = bulk(f'{el1}3{el2}', 'L12', a=a)
                if atoms1 and len(atoms1) > 0:
                    yield atoms1, name
                    log(f"DEBUG: Successfully generated L12 A3B: {name}", level="DEBUG")
            except Exception as e: log(f"WARN: Failed generating L12 {el1}3{el2} a={a:.2f}: {e}", level="WARN")

            # L12 (B3A)
            try:
                name = f"{el2}3{el1}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12 B3A: {name}", level="DEBUG")
                atoms2 = bulk(f'{el2}3{el1}', 'L12', a=a)
                if atoms2 and len(atoms2) > 0:
                    yield atoms2, name
                    log(f"DEBUG: Successfully generated L12 B3A: {name}", level="DEBUG")
            except Exception as e: log(f"WARN: Failed generating L12 {el2}3{el1} a={a:.2f}: {e}", level="WARN")


    # ホイスラー合金 (L21, X2YZ)
    if len(species_list) >= 3:
        log(f"DEBUG: Generating Heusler candidates for {species_list}...", level="DEBUG") # Log message updated
        heusler_lattice_constants = np.linspace(4.5, 6.5, 8) # L21系は少し大きめ

        for (elX, elY, elZ), a in product(permutations(species_list, 3), heusler_lattice_constants):
            # L21 (Full Heusler, X2YZ)
            try:
                formula_l21 = f'{elX}2{elY}{elZ}'
                name = f"{formula_l21}_L21_Heusler_a{a:.2f}"
                log(f"DEBUG: Trying L21 (Full Heusler): {name}", level="DEBUG")
                # Wyckoff sites: X(8c)@(1/4,1/4,1/4), Y(4a)@(0,0,0), Z(4b)@(1/2,1/2,1/2)
                atoms = ase_crystal(
                    [elX, elY, elZ],
                    basis=[(0.25, 0.25, 0.25), (0, 0, 0), (0.5, 0.5, 0.5)],
                    spacegroup=225, # Fm-3m
                    cellpar=[a, a, a, 90, 90, 90],
                    onduplicates='warn', primitive_cell=False
                )
                if atoms and len(atoms) == 16: # Conventional cell
                    # Assign symbols based on multiplicity
                    atoms.set_chemical_symbols([elX]*8 + [elY]*4 + [elZ]*4)
                    yield atoms, name
                    log(f"DEBUG: Successfully generated L21 Heusler: {name}", level="DEBUG")
            except Exception as e_l21:
                log(f"WARN: Failed L21 Heusler {formula_l21} a={a:.2f}: {e_l21}", level="WARN")

            # --- ▼▼▼ Inverse Heusler sections removed ▼▼▼ ---
            # (Y2XZ type generation block removed)
            # (XYZX type generation block removed)
            # --- ▲▲▲ Inverse Heusler sections removed ▲▲▲ ---

    # C1b (Half Heusler, XYZ)
    if len(species_list) >= 3:
        lattice_constants_c1b = np.linspace(3.5, 6.5, 8) # Use original lattice constants range for C1b
        for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants_c1b):
            try:
                formula_c1b = f'{el1}{el2}{el3}'
                name = f"{formula_c1b}_C1b_HalfHeusler_a{a:.2f}"
                log(f"DEBUG: Trying C1b (Half Heusler): {name}", level="DEBUG")
                # Wyckoff sites in F-43m (216): e.g., 4a(0,0,0), 4c(1/4,1/4,1/4), 4d(3/4,3/4,3/4) or similar
                # ASE crystal can handle this if basis is correct
                atoms = ase_crystal(
                    [el1, el2, el3],
                    basis=[(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)], # Example basis, check literature!
                    spacegroup=216, # F-43m
                    cellpar=[a, a, a, 90, 90, 90],
                    onduplicates='warn', primitive_cell=False
                )
                if atoms and len(atoms) == 12: # Conventional cell
                    atoms.set_chemical_symbols([el1]*4 + [el2]*4 + [el3]*4) # Assign based on multiplicity
                    yield atoms, name
                    log(f"DEBUG: Successfully generated C1b HalfHeusler: {name}", level="DEBUG")
            except Exception as e_c1b:
                log(f"WARN: Failed C1b HalfHeusler {formula_c1b} a={a:.2f}: {e_c1b}", level="WARN")
                
def generate_specific_ternary_phases(species_list: List[str]):
    """13) 特定の既知の三元秩序相 (Al3FePt5, AlFePt2 など)"""
    # この関数は特定の組成と構造をターゲットにする
    required_elements = {"Al", "Fe", "Pt"}
    if not required_elements.issubset(set(species_list)):
        log("DEBUG: Skipping specific ternary phases, required elements (Al, Fe, Pt) not all present in species_list.", level="DEBUG")
        return

    lattice_constants = np.linspace(3.8, 4.2, 5) # L12系は比較的小さい
    lattice_constants_hex = np.linspace(4.5, 5.5, 5) # C14系は少し大きい

    # --- Al3FePt5 (L12 派生, Pm-3m, No. 221) ---
    # Wyckoff sites: Pt(1a)@(0,0,0), Pt(1b)@(0.5,0.5,0.5), (Al/Fe)(3c)@(0,0.5,0.5)
    # 実際には Pt(1a), (Pt,Fe)(1b), Al(3c) のような占有かもしれない
    # 簡単のため、Al3(Fe1Pt1)Pt4 = Al3FePt5 (8原子セル)を仮定
    # Feを1bサイト、Ptを1aと3cサイトの一部に配置する
    # サイト占有の詳細はデータベース参照推奨
    for a in lattice_constants:
        try:
            name = f"Al3FePt5_L12derived_Pm3m_a{a:.2f}"
            log(f"DEBUG: Trying specific ternary: {name}", level="DEBUG")
            # Basis for Pm-3m with approximate stoichiometry
            # 1a: Pt @ (0,0,0)
            # 1b: Fe @ (0.5, 0.5, 0.5)
            # 3c: Al @ (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)
            # 3d: Pt @ (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5) <- Maybe Pt occupies this too?
            # Let's try a simple unit cell based on L12
            atoms = bulk('AlPt3', 'L12', a=a) # Start with AlPt3 L12
            if atoms and len(atoms) == 4:
                 # Replace one Pt with Fe, stoichiometry doesn't match target exactly
                 pt_indices = [i for i, sym in enumerate(atoms.symbols) if sym == 'Pt']
                 if pt_indices:
                     atoms[pt_indices[0]].symbol = 'Fe'
                     # Now it's AlFePt2, rename for clarity
                     name = f"AlFePt2_L12derived_Pm3m_a{a:.2f}"
                     log(f"DEBUG: Generated L12-derived AlFePt2 instead: {name}", level="DEBUG")
                     yield atoms, name

            # A more direct attempt for Al3FePt5 via crystal (8 atoms/cell needed)
            # Spacegroup 221 (Pm-3m)
            # Wyckoff positions:
            # 1a: 0,0,0
            # 1b: 1/2,1/2,1/2
            # 3c: 0,1/2,1/2 (and permutations)
            # 3d: 1/2,0,0 (and permutations)
            # To get Al3FePt5 (needs 9 atoms?), let's assume a supercell or approximate occupancy.
            # Example: 1a=Pt, 1b=Fe, 3c=Al, 3d=Pt -> Al3FePt4 in unit cell
            atoms_pm3m = ase_crystal(
                ['Pt', 'Fe', 'Al', 'Pt'],
                basis=[(0, 0, 0),             # 1a
                       (0.5, 0.5, 0.5),       # 1b
                       (0, 0.5, 0.5),         # 3c representative
                       (0.5, 0, 0)],          # 3d representative
                spacegroup=221,
                cellpar=[a, a, a, 90, 90, 90],
                onduplicates='warn', primitive_cell=False,
                # size=(2,1,1) # Try doubling cell?
            )
            # This generates Al3FePt4 in the 8-atom conventional cell.
            if atoms_pm3m and len(atoms_pm3m) == 8:
                 # Check/set symbols based on Wyckoff multiplicity
                 symbols_final = []
                 scaled_pos = atoms_pm3m.get_scaled_positions()
                 for p in scaled_pos:
                     is_1a = np.allclose(p, [0,0,0], atol=1e-3)
                     is_1b = np.allclose(p, [0.5,0.5,0.5], atol=1e-3)
                     is_3c = (np.isclose(p[0], 0) and np.isclose(p[1], 0.5) and np.isclose(p[2], 0.5)) or \
                             (np.isclose(p[0], 0.5) and np.isclose(p[1], 0) and np.isclose(p[2], 0.5)) or \
                             (np.isclose(p[0], 0.5) and np.isclose(p[1], 0.5) and np.isclose(p[2], 0))
                     is_3d = (np.isclose(p[0], 0.5) and np.isclose(p[1], 0) and np.isclose(p[2], 0)) or \
                             (np.isclose(p[0], 0) and np.isclose(p[1], 0.5) and np.isclose(p[2], 0)) or \
                             (np.isclose(p[0], 0) and np.isclose(p[1], 0) and np.isclose(p[2], 0.5))

                     if is_1a: symbols_final.append('Pt')
                     elif is_1b: symbols_final.append('Fe')
                     elif is_3c: symbols_final.append('Al')
                     elif is_3d: symbols_final.append('Pt')
                     else: symbols_final.append('?') # Should not happen

                 if symbols_final.count('?') == 0 and \
                    symbols_final.count('Pt') == 4 and \
                    symbols_final.count('Fe') == 1 and \
                    symbols_final.count('Al') == 3:
                     atoms_pm3m.set_chemical_symbols(symbols_final)
                     name_pm3m = f"Al3FePt4_Pm3m_a{a:.2f}"
                     log(f"DEBUG: Successfully generated specific ternary: {name_pm3m}", level="DEBUG")
                     yield atoms_pm3m, name_pm3m
                 else:
                     log(f"WARN: Symbol assignment failed for Pm-3m structure a={a:.2f}", level="WARN")

        except Exception as e_l12d:
            log(f"WARN: Failed generating L12-derived ternary a={a:.2f}: {e_l12d}", level="WARN")

    # --- AlFePt2 (C14 派生, P63/mmc, No. 194) ---
    # Wyckoff sites example for MgZn2: Mg(4f)@(1/3,2/3,z), Zn(2a)@(0,0,0), Zn(6h)@(x,2x,1/4)
    # Need specific basis for AlFePt2
    # Example basis (adjust based on literature): Al(4f), Fe(2a), Pt(6h)? Or Al(2a), Fe(4f), Pt(6h)?
    # Assuming Al(4f), Fe(2a), Pt(6h) based on common site preferences
    # Parameters need refinement from database/literature
    z_4f = 0.0625 # Example value
    x_6h = 0.8333 # Example value
    ideal_ca_ratio_c14 = 1.633

    for a in lattice_constants_hex:
        c = a * ideal_ca_ratio_c14 # Use ideal ratio for now
        try:
            name = f"AlFePt2_C14derived_P63mmc_a{a:.2f}_c{c:.2f}"
            log(f"DEBUG: Trying specific ternary: {name}", level="DEBUG")
            atoms = ase_crystal(
                ['Al', 'Fe', 'Pt'], # Order matches basis points
                basis=[(1/3, 2/3, z_4f), # 4f site for Al
                       (0, 0, 0),        # 2a site for Fe
                       (x_6h, 2*x_6h, 1/4)], # 6h site for Pt
                spacegroup=194,
                cellpar=[a, a, c, 90, 90, 120],
                onduplicates='warn', primitive_cell=False
            )
            # Conventional cell for C14 (AB2) has 12 atoms (4 A, 8 B) -> (4 Al, 8 (Fe/Pt))?
            # Stoichiometry AlFePt2 -> 1:1:2 ratio. Cell might need 4 units -> 16 atoms?
            # If ASE generates 12 atoms (standard C14 conventional cell):
            if atoms and len(atoms) == 12:
                 # Assign symbols based on multiplicity: 4f=Al, 2a=Fe, 6h=Pt -> 4 Al, 2 Fe, 6 Pt? (Doesn't match AlFePt2)
                 # Let's try assigning Al to 4f, and Fe/Pt to 2a/6h to get Al4(Fe2Pt6)
                 # This doesn't match target stoichiometry AlFePt2.
                 # Need a specific structure model or supercell approach.
                 # Alternative: Start with MgZn2 C14 and substitute atoms?
                 atoms_c14_base = bulk('MgZn2', 'C14', a=a, c=c)
                 if atoms_c14_base and len(atoms_c14_base) == 12:
                     mg_indices = [i for i, sym in enumerate(atoms_c14_base.symbols) if sym == 'Mg'] # 4 atoms
                     zn_indices = [i for i, sym in enumerate(atoms_c14_base.symbols) if sym == 'Zn'] # 8 atoms
                     if len(mg_indices)==4 and len(zn_indices)==8:
                         atoms_c14_base.symbols[mg_indices] = 'Al' # Replace Mg with Al
                         # Replace Zn sites with Fe and Pt (2 Fe, 6 Pt) to approximate AlFePt2? Not quite 1:1:2 ratio this way.
                         # Or replace 4 Zn with Fe, 4 Zn with Pt -> Al4Fe4Pt4 ?
                         # Let's try replacing Zn proportionally: 1/4 Fe, 3/4 Pt for AlFePt2
                         # Simpler: replace 2 Zn with Fe, 6 Zn with Pt -> Al4Fe2Pt6
                         zn_indices_for_fe = zn_indices[:2]
                         zn_indices_for_pt = zn_indices[2:]
                         atoms_c14_base.symbols[zn_indices_for_fe] = 'Fe'
                         atoms_c14_base.symbols[zn_indices_for_pt] = 'Pt'
                         name = f"Al4Fe2Pt6_C14derived_Subst_a{a:.2f}_c{c:.2f}"
                         log(f"DEBUG: Generated C14-derived Al4Fe2Pt6 instead: {name}", level="DEBUG")
                         yield atoms_c14_base, name
            elif atoms:
                 log(f"WARN: Generated C14 structure for {name} has unexpected atom count: {len(atoms)}", level="WARN")

        except ValueError as ve:
             if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk skip C14 base", level="DEBUG")
             else: log(f"WARN: Failed generating C14-derived ternary a={a:.2f}, c={c:.2f}: {ve}", level="WARN")
        except Exception as e_c14d:
            log(f"WARN: Failed generating C14-derived ternary a={a:.2f}, c={c:.2f}: {e_c14d}", level="WARN")
            
                            

def generate_tcp_candidates(species_list: List[str]):
    """4) TCP（Frank–Kasper）・関連相"""
    lattice_constants_a = np.linspace(4.0, 9.0, 5)
    log("Generating candidates (TCP Phases)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_a):
        # A15 (Cr3Si type, A3B) - Try 'A15' name
        try:
            name = f"{el1}3{el2}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15: {name}", level="DEBUG")
            atoms1 = bulk(f'{el1}3{el2}', 'A15', a=a)
            if atoms1 and len(atoms1) > 0: yield atoms1, name; log(f"DEBUG: Successfully generated A15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: A15" in str(ve): log(f"DEBUG: bulk does not recognize 'A15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed A15 {el1}3{el2} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed A15 {el1}3{el2} a={a:.2f}: {e}", level="WARN")
        try:
            name = f"{el2}3{el1}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15: {name}", level="DEBUG")
            atoms2 = bulk(f'{el2}3{el1}', 'A15', a=a)
            if atoms2 and len(atoms2) > 0: yield atoms2, name; log(f"DEBUG: Successfully generated A15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: A15" in str(ve): log(f"DEBUG: bulk does not recognize 'A15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed A15 {el2}3{el1} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed A15 {el2}3{el1} a={a:.2f}: {e}", level="WARN")

def generate_laves_candidates(species_list: List[str]):
    """5) ラーベス相（C14/C15/C36）"""
    lattice_constants = np.linspace(4.0, 8.0, 8)
    log("Generating candidates (Laves Phases, AB2)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        stoich = f'{el1}{el2}2'; stoich_rev = f'{el2}{el1}2'
        # C14 (Hexagonal)
        try:
            name = f"{stoich}_C14_a{a:.2f}"; log(f"DEBUG: Trying C14: {name}", level="DEBUG")
            atoms = bulk(stoich, 'C14', a=a, c=a*1.633)
            if atoms and len(atoms) > 0: yield atoms, name; log(f"DEBUG: Successfully generated C14: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk does not recognize 'C14'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C14 {stoich} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C14 {stoich} a={a:.2f}: {e}", level="WARN")
        try:
            name = f"{stoich_rev}_C14_a{a:.2f}"; log(f"DEBUG: Trying C14: {name}", level="DEBUG")
            atoms_rev = bulk(stoich_rev, 'C14', a=a, c=a*1.633)
            if atoms_rev and len(atoms_rev) > 0: yield atoms_rev, name; log(f"DEBUG: Successfully generated C14: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk does not recognize 'C14'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C14 {stoich_rev} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C14 {stoich_rev} a={a:.2f}: {e}", level="WARN")
        # C15 (Cubic)
        try:
            name = f"{stoich}_C15_a{a:.2f}"; log(f"DEBUG: Trying C15: {name}", level="DEBUG")
            atoms = bulk(stoich, 'C15', a=a)
            if atoms and len(atoms) > 0: yield atoms, name; log(f"DEBUG: Successfully generated C15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk does not recognize 'C15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C15 {stoich} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C15 {stoich} a={a:.2f}: {e}", level="WARN")
        try:
            name = f"{stoich_rev}_C15_a{a:.2f}"; log(f"DEBUG: Trying C15: {name}", level="DEBUG")
            atoms_rev = bulk(stoich_rev, 'C15', a=a)
            if atoms_rev and len(atoms_rev) > 0: yield atoms_rev, name; log(f"DEBUG: Successfully generated C15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk does not recognize 'C15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C15 {stoich_rev} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C15 {stoich_rev} a={a:.2f}: {e}", level="WARN")
        # C36 (Hexagonal) - ASE bulk might not support 'C36', skipping for robustness

def generate_doped_alloy_candidates(species_list: List[str]):
    """6) 合金への単一原子または複数原子ドープ系 (スーパーセルを使用)"""
    base_structures_mono = ['fcc', 'bcc']
    base_structures_binary = ['L10', 'L12', 'B2']
    supercell_matrices = {
        "211": [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        "121": [[1, 0, 0], [0, 2, 0], [0, 0, 1]],
        "112": [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        "221": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
        "222": [[2, 0, 0], [0, 2, 0], [0, 0, 2]], # Add 2x2x2 back
    }
    lattice_constants = np.linspace(2.8, 5.5, 6)
    # --- ▼▼▼ ドープ原子数と種類の選択肢を追加 ▼▼▼ ---
    # num_to_dope_options = [1, 2] # ドープする原子の総数
    dopant_combinations = []
    if len(species_list) >= 2:
        # 単一元素ドープ
        for dopant in species_list: dopant_combinations.append([dopant])
    if len(species_list) >= 3:
        # 2元素ドープ (例: Fe 1個, Pt 1個)
        for combo in combinations(species_list, 2): dopant_combinations.append(list(combo))
    # --- ▲▲▲ ここまで ▲▲▲ ---

    log(f"Generating candidates (Doped Alloys, dopants: {dopant_combinations})...", level="DEBUG")
    if len(species_list) < 2: return

    # Case 1: 単純金属へのドープ
    for host_element in species_list:
        # ドーパントリストからホスト自身を除外し、さらに組み合わせを選択
        possible_dopants = [d for d_list in dopant_combinations for d in d_list if d != host_element]
        if not possible_dopants: continue

        for base_crystal, a, dopant_elements_to_add, (sc_name, sc_matrix) in product(
            base_structures_mono, lattice_constants, dopant_combinations, supercell_matrices.items()
        ):
            # ホスト元素と同じ元素をドープリストから除く
            actual_dopants = [d for d in dopant_elements_to_add if d != host_element]
            if not actual_dopants: continue # ドープする元素がない場合はスキップ

            num_to_dope = len(actual_dopants)
            dopant_str = "".join(sorted(actual_dopants))
            name = f"{host_element}_{base_crystal}_a{a:.2f}_doped_{dopant_str}_sc{sc_name}"
            log(f"DEBUG: Trying doped mono: {name}", level="DEBUG")
            try:
                is_cubic = base_crystal in ['fcc', 'bcc']
                unit_cell = bulk(host_element, crystalstructure=base_crystal, a=a, cubic=is_cubic)
                if not unit_cell: continue
                super_cell = ase_make_supercell(unit_cell, sc_matrix)
                if not super_cell or len(super_cell) <= num_to_dope: continue # ドープできない場合はスキップ

                doped_cell = super_cell.copy()
                possible_indices = list(range(len(doped_cell)))
                random.shuffle(possible_indices)
                doped_site_indices = possible_indices[:num_to_dope]

                # --- ▼▼▼ 複数ドープに対応 ▼▼▼ ---
                doped_count = 0
                for site_idx, dopant_symbol in zip(doped_site_indices, actual_dopants):
                    if doped_cell[site_idx].symbol == host_element: # ホスト原子のみ置換
                        doped_cell[site_idx].symbol = dopant_symbol
                        doped_count += 1
                # --- ▲▲▲ ここまで ▲▲▲ ---

                # 実際にドープされた原子数が意図通りか確認
                if doped_count == num_to_dope:
                    final_symbols = doped_cell.get_chemical_symbols()
                    # Ensure all intended dopants are present
                    if all(d in final_symbols for d in actual_dopants):
                         log(f"DEBUG: Generated doped mono: {name} ({doped_count} doped)", level="DEBUG")
                         yield doped_cell, name
                    else:
                         log(f"DEBUG: Dopant placement failed for {name}, skipping.", level="DEBUG")
                else:
                    log(f"DEBUG: Could only dope {doped_count}/{num_to_dope} atoms for {name}, skipping.", level="DEBUG")

            except Exception as e: log(f"WARN: Failed generating doped mono {name}: {e}", level="WARN")


    # Case 2: 二元合金へのドープ (三元系生成)
    if len(species_list) >= 3:
        for els_combination in combinations(species_list, 3):
             el1, el2, el3 = els_combination # el1, el2 がベース、el3 がドーパント
             base_pair = (el1, el2)

             for base_crystal, a, (sc_name, sc_matrix) in product(
                 base_structures_binary, lattice_constants, supercell_matrices.items()
             ):
                formulas_to_try = []
                if base_crystal == 'L10': formulas_to_try = [f"{el1}{el2}", f"{el2}{el1}"]
                elif base_crystal == 'L12': formulas_to_try = [f"{el1}3{el2}", f"{el2}3{el1}"]
                elif base_crystal == 'B2': formulas_to_try = [f"{el1}{el2}", f"{el2}{el1}"] # Use ase.lattice for B2

                for formula in formulas_to_try:
                    # --- ▼▼▼ 複数ドープに対応 ▼▼▼ ---
                    # ここでは例として el3 を1原子ドープする (generate_doped_alloy_candidates の最初の部分と同様のロジック)
                    dopant_elements_to_add = [el3]
                    num_to_dope = 1
                    dopant_str = el3
                    # --- ▲▲▲ ここまで ▲▲▲ ---

                    name = f"{formula}_{base_crystal}_a{a:.2f}_doped_{dopant_str}_sc{sc_name}"
                    log(f"DEBUG: Trying doped binary: {name}", level="DEBUG")
                    unit_cell = None; super_cell = None
                    try:
                        is_cubic_binary = base_crystal in ['L12', 'B2']
                        if base_crystal == 'B2': # CsCl structure
                            # Make B2 cell manually if needed, bulk might not handle all element combos well
                            atoms_b2 = ase_crystal(
                                symbols=[el1, el2], # Correct order based on formula
                                basis=[(0, 0, 0), (0.5, 0.5, 0.5)],
                                spacegroup=221, # Pm-3m (same as CsCl)
                                cellpar=[a, a, a, 90, 90, 90]
                            )
                            unit_cell = atoms_b2
                        else:
                            unit_cell = bulk(formula, base_crystal, a=a, cubic=is_cubic_binary)

                        if not unit_cell: continue
                        super_cell = ase_make_supercell(unit_cell, sc_matrix)
                        if not super_cell or len(super_cell) <= num_to_dope: continue

                        doped_cell = super_cell.copy()
                        possible_indices = list(range(len(doped_cell)))
                        random.shuffle(possible_indices)
                        doped_site_indices = possible_indices[:num_to_dope]

                        # --- ▼▼▼ 複数ドープに対応 ▼▼▼ ---
                        doped_count = 0
                        # Try to replace base atoms (el1 or el2) preferentially
                        sites_to_replace = doped_site_indices # Start with random sites
                        indices_el1 = [i for i, sym in enumerate(doped_cell.symbols) if sym == el1]
                        indices_el2 = [i for i, sym in enumerate(doped_cell.symbols) if sym == el2]
                        if len(indices_el1) >= num_to_dope // 2 and len(indices_el2) >= num_to_dope - (num_to_dope // 2):
                             # Try replacing roughly half el1 and half el2 if possible
                             random.shuffle(indices_el1); random.shuffle(indices_el2)
                             sites_to_replace = indices_el1[:num_to_dope // 2] + indices_el2[:num_to_dope - (num_to_dope // 2)]

                        for site_idx, dopant_symbol in zip(sites_to_replace, dopant_elements_to_add):
                            # Allow doping regardless of original site type for simplicity here
                            # original_symbol = doped_cell[site_idx].symbol
                            # if original_symbol in [el1, el2]: # Only replace base atoms? Or allow replacing already doped?
                            doped_cell[site_idx].symbol = dopant_symbol
                            doped_count += 1
                        # --- ▲▲▲ ここまで ▲▲▲ ---

                        if doped_count == num_to_dope:
                            final_symbols = doped_cell.get_chemical_symbols()
                            final_composition_set = set(final_symbols)
                            required_set_current = {el1, el2, el3} # Expect all three to be present
                            if final_composition_set == required_set_current:
                                log(f"DEBUG: Generated doped binary: {name}", level="DEBUG")
                                yield doped_cell, name
                            else:
                                log(f"DEBUG: Skipped doped binary {name} - wrong final composition {final_composition_set}", level="DEBUG")
                        else:
                             log(f"DEBUG: Could only dope {doped_count}/{num_to_dope} for {name}, skipping.", level="DEBUG")

                    except ValueError as ve:
                        if unit_cell is None and f"Unknown structure: {base_crystal}" in str(ve): log(f"DEBUG: bulk skip {formula} {base_crystal}", level="DEBUG")
                        elif unit_cell is None and "crystal requires" in str(ve): log(f"DEBUG: ase_crystal failed for {formula} {base_crystal} a={a:.2f}: {ve}", level="DEBUG")
                        else: log(f"WARN: ValueError for {name}: {ve}", level="WARN")
                    except Exception as e: log(f"WARN: Error for {name}: {e}", level="WARN")

def generate_strained_candidates(species_list: List[str]):
    """14) 代表的な構造に歪みを加えた候補"""
    log("Generating candidates (Strained Prototypes)...", level="DEBUG")
    base_generators = [
        generate_elemental_candidates,
        generate_simple_prototype_candidates,
        generate_intermetallic_candidates, # Include Heuslers etc.
        generate_specific_ternary_phases,
    ]
    # Define strain tensors (examples)
    # epsilon = small strain value
    epsilon = 0.05
    strains = {
        "uniaxial_x": np.array([[1 + epsilon, 0, 0], [0, 1, 0], [0, 0, 1]]),
        "uniaxial_y": np.array([[1, 0, 0], [0, 1 + epsilon, 0], [0, 0, 1]]),
        "uniaxial_z": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1 + epsilon]]),
        "biaxial_xy": np.array([[1 + epsilon, 0, 0], [0, 1 + epsilon, 0], [0, 0, 1]]),
        # Shear strain xy
        "shear_xy": np.array([[1, epsilon, 0], [epsilon, 1, 0], [0, 0, 1]]),
        # Volume conserving strains need careful construction, e.g., using determinant = 1
        # Example: Uniaxial strain with Poisson's ratio effect (approximate)
        "vol_conserve_x": np.array([[1 + epsilon, 0, 0],
                                     [0, 1 - epsilon/2, 0],
                                     [0, 0, 1 - epsilon/2]]), # Simplistic, assumes poisson ~ 0.5
    }
    # Apply only a subset to avoid too many candidates
    strains_to_apply = ["uniaxial_z", "shear_xy", "vol_conserve_x"]

    generated_base_count = 0
    generated_strained_count = 0

    for generator_func in base_generators:
        try:
            for base_atoms, base_name in generator_func(species_list):
                generated_base_count += 1
                if base_atoms is None or len(base_atoms) == 0: continue

                # Apply selected strains
                for strain_name in strains_to_apply:
                    strain_matrix = strains[strain_name]
                    try:
                        strained_atoms = base_atoms.copy()
                        # Apply strain: new_cell = old_cell @ strain_matrix
                        # Note: ASE uses cell vectors as rows, so we might need transpose
                        # Let's assume strain_matrix is applied correctly by set_cell
                        new_cell = strained_atoms.cell @ strain_matrix.T # Apply to row vectors
                        strained_atoms.set_cell(new_cell, scale_atoms=True)

                        # Check minimum distances after strain
                        too_close = False
                        final_symbols = strained_atoms.get_chemical_symbols()
                        dists = strained_atoms.get_all_distances(mic=True)
                        for i, j in combinations(range(len(strained_atoms)), 2):
                            min_r1 = get_covalent_radius(final_symbols[i])
                            min_r2 = get_covalent_radius(final_symbols[j])
                            if dists[i,j] < (min_r1 + min_r2) * 0.75: # Stricter check for strained
                                too_close = True
                                break
                        if too_close:
                            log(f"DEBUG: Skipping strained structure {base_name}_{strain_name} due to close atoms after strain.", level="DEBUG")
                            continue

                        strained_name = f"{base_name}_strain_{strain_name}"
                        log(f"DEBUG: Generated strained candidate: {strained_name}", level="DEBUG")
                        yield strained_atoms, strained_name
                        generated_strained_count += 1
                    except Exception as e_strain:
                        log(f"WARN: Failed applying strain {strain_name} to {base_name}: {e_strain}", level="WARN")

        except Exception as e_gen:
             log(f"WARN: Error in base generator {generator_func.__name__} for strain: {e_gen}", level="WARN")

    log(f"DEBUG: Generated {generated_strained_count} strained structures from {generated_base_count} base structures.", level="DEBUG")
    

def generate_orthorhombic_candidates(species_list: List[str]):
    """7) 代表的な斜方晶系プロトタイプ構造"""
    lattice_constants_a = np.linspace(3.0, 7.0, 4)
    lattice_constants_b = np.linspace(3.0, 7.0, 4)
    lattice_constants_c = np.linspace(3.0, 7.0, 4)
    log("Generating candidates (Orthorhombic Prototypes)...", level="DEBUG")
    if len(species_list) < 1: return

    # α-Uranium (A20)
    for element, a, b, c in product(species_list, lattice_constants_a, lattice_constants_b, lattice_constants_c):
        name = f"{element}_alphaU_a{a:.2f}_b{b:.2f}_c{c:.2f}"; log(f"DEBUG: Trying Orthorhombic alpha-U: {name}", level="DEBUG")
        try:
            atoms = ase_crystal(element, basis=[(0, 0.105, 0.25)], spacegroup=63, cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
            if atoms and len(atoms) > 0: yield atoms, name; log(f"DEBUG: Generated alpha-U: {name}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed generating alpha-U {name}: {e}", level="WARN")

    # CrB (B33)
    if len(species_list) >= 2:
        y_coords = np.linspace(0.1, 0.4, 3)
        for (el1, el2), a, b, c, y1, y2 in product(permutations(species_list, 2), lattice_constants_a, lattice_constants_b, lattice_constants_c, y_coords, y_coords):
            if abs(y1 - y2) < 0.05: continue
            name = f"{el1}{el2}_CrB_a{a:.2f}_b{b:.2f}_c{c:.2f}_y{y1:.2f}_{y2:.2f}"; log(f"DEBUG: Trying Orthorhombic CrB: {name}", level="DEBUG")
            try:
                atoms = ase_crystal([el1, el2], basis=[(0, y1, 0.25), (0, y2, 0.25)], spacegroup=63, cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
                if atoms and len(atoms) > 0: yield atoms, name; log(f"DEBUG: Generated CrB: {name}", level="DEBUG")
            except Exception as e: log(f"WARN: Failed generating CrB {name}: {e}", level="WARN")

def generate_ternary_fcc_derivates(species_list: List[str]):
    """8) fcc 派生の三元秩序相 (L1₂, L1₀ 拡張)"""
    lattice_constants = np.linspace(3.5, 5.0, 8)
    ca_ratios = np.linspace(0.9, 1.2, 4)
    log("Generating candidates (Ternary FCC derivatives L12/L10)...", level="DEBUG")
    if len(species_list) < 3: return

    for (el_maj, el_min1, el_min2), a in product(permutations(species_list, 3), lattice_constants):
        # L12 (A3B) based
        try:
            name_base = f"{el_maj}3{el_min1}_L12_a{a:.2f}"; unit_cell = bulk(f"{el_maj}3{el_min1}", "L12", a=a)
            if unit_cell and len(unit_cell) == 4:
                 atoms_A_doped = unit_cell.copy(); a_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_maj]
                 if a_sites: atoms_A_doped[a_sites[0]].symbol = el_min2; name = f"{name_base}_dopedA_{el_min2}"; log(f"DEBUG: Trying L12 derived: {name}", level="DEBUG"); yield atoms_A_doped, name; log(f"DEBUG: Generated L12 derived: {name}", level="DEBUG")
                 atoms_B_doped = unit_cell.copy(); b_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_min1]
                 if b_sites: atoms_B_doped[b_sites[0]].symbol = el_min2; name = f"{name_base}_dopedB_{el_min2}"; log(f"DEBUG: Trying L12 derived: {name}", level="DEBUG"); yield atoms_B_doped, name; log(f"DEBUG: Generated L12 derived: {name}", level="DEBUG")
                 sc_matrix = [[2,0,0],[0,2,0],[0,0,2]]; super_cell = ase_make_supercell(unit_cell, sc_matrix)
                 if super_cell and len(super_cell) == 32: atoms_sc_doped = super_cell.copy(); atoms_sc_doped[0].symbol = el_min2; name = f"{name_base}_sc222_doped_{el_min2}"; log(f"DEBUG: Trying L12 supercell: {name}", level="DEBUG"); yield atoms_sc_doped, name; log(f"DEBUG: Generated L12 supercell: {name}", level="DEBUG")
        except ValueError as ve:
             if "Unknown structure: L12" in str(ve): log(f"DEBUG: bulk skip L12 base", level="DEBUG")
             else: log(f"WARN: Failed L12 ternary base {el_maj}3{el_min1} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed L12 ternary {el_maj}3{el_min1} a={a:.2f}: {e}", level="WARN")
        # L10 (AB) based
        for ca_ratio in ca_ratios:
            try:
                name_base = f"{el_maj}{el_min1}_L10_a{a:.2f}_ca{ca_ratio:.2f}"; unit_cell = bulk(f"{el_maj}{el_min1}", "L10", a=a, c=a*ca_ratio)
                if unit_cell and len(unit_cell) >= 2: # Allow conventional cell if generated
                     atoms_A_doped = unit_cell.copy(); a_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_maj]
                     if a_sites: atoms_A_doped[a_sites[0]].symbol = el_min2; name = f"{name_base}_dopedA_{el_min2}"; log(f"DEBUG: Trying L10 derived: {name}", level="DEBUG"); yield atoms_A_doped, name; log(f"DEBUG: Generated L10 derived: {name}", level="DEBUG")
                     atoms_B_doped = unit_cell.copy(); b_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_min1]
                     if b_sites: atoms_B_doped[b_sites[0]].symbol = el_min2; name = f"{name_base}_dopedB_{el_min2}"; log(f"DEBUG: Trying L10 derived: {name}", level="DEBUG"); yield atoms_B_doped, name; log(f"DEBUG: Generated L10 derived: {name}", level="DEBUG")
            except ValueError as ve:
                 if "Unknown structure: L10" in str(ve): log(f"DEBUG: bulk skip L10 base", level="DEBUG")
                 else: log(f"WARN: Failed L10 ternary base {el_maj}{el_min1} a={a:.2f}, ca={ca_ratio:.2f}: {ve}", level="WARN")
            except Exception as e: log(f"WARN: Failed L10 ternary {el_maj}{el_min1} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")

def generate_ternary_b2_derivates(species_list: List[str]):
    """9) B2/DO₃/B32 派生の三元秩序相"""
    lattice_constants_b2 = np.linspace(2.8, 3.5, 6)
    lattice_constants_do3 = np.linspace(5.5, 6.5, 6)
    ca_ratios = np.linspace(0.9, 1.2, 4)
    log("Generating candidates (Ternary B2/DO3 derivatives)...", level="DEBUG")
    if len(species_list) < 3: return

    for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants_b2):
        # B2 (AB) based
        for ca_ratio in ca_ratios:
             try:
                 name_base = f"{el1}{el2}_B2_a{a:.2f}_ca{ca_ratio:.2f}"
                 atoms = BodyCenteredCubic(symbol=el1, latticeconstant=a); atoms.set_chemical_symbols([el1, el2])
                 cell_new = atoms.cell.copy(); cell_new[2, 2] *= ca_ratio; atoms.set_cell(cell_new, scale_atoms=True)
                 if atoms and len(atoms) == 2:
                     atoms_corner_doped = atoms.copy(); corner_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el1]
                     if corner_sites: atoms_corner_doped[corner_sites[0]].symbol = el3; name = f"{name_base}_dopedCorner_{el3}"; log(f"DEBUG: Trying B2 derived: {name}", level="DEBUG"); yield atoms_corner_doped, name; log(f"DEBUG: Generated B2 derived: {name}", level="DEBUG")
                     atoms_center_doped = atoms.copy(); center_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el2]
                     if center_sites: atoms_center_doped[center_sites[0]].symbol = el3; name = f"{name_base}_dopedCenter_{el3}"; log(f"DEBUG: Trying B2 derived: {name}", level="DEBUG"); yield atoms_center_doped, name; log(f"DEBUG: Generated B2 derived: {name}", level="DEBUG")
             except Exception as e: log(f"WARN: Failed B2 ternary {el1}{el2} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")

    # DO3 (A3B or AB3) based
    for (el_maj, el_min, el_dopant), a in product(permutations(species_list, 3), lattice_constants_do3):
        try:
            formula = f"{el_maj}3{el_min}"; name_base = f"{formula}_DO3_a{a:.2f}"; log(f"DEBUG: Trying DO3 base: {name_base}", level="DEBUG")
            atoms = ase_crystal([el_maj, el_min], basis=[(0.25, 0.25, 0.25), (0, 0, 0)], spacegroup=225, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if atoms and len(atoms) == 16:
                 atoms.set_chemical_symbols([el_maj]*12 + [el_min]*4); log(f"DEBUG: Generated DO3 base {name_base}", level="DEBUG")
                 atoms_maj_doped = atoms.copy(); maj_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el_maj]
                 if maj_sites: atoms_maj_doped[maj_sites[0]].symbol = el_dopant; name = f"{name_base}_dopedMaj_{el_dopant}"; log(f"DEBUG: Trying DO3 derived: {name}", level="DEBUG"); yield atoms_maj_doped, name; log(f"DEBUG: Generated DO3 derived: {name}", level="DEBUG")
                 atoms_min_doped = atoms.copy(); min_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el_min]
                 if min_sites: atoms_min_doped[min_sites[0]].symbol = el_dopant; name = f"{name_base}_dopedMin_{el_dopant}"; log(f"DEBUG: Trying DO3 derived: {name}", level="DEBUG"); yield atoms_min_doped, name; log(f"DEBUG: Generated DO3 derived: {name}", level="DEBUG")
            else: log(f"DEBUG: Failed DO3 base {name_base}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed generating DO3 ternary for {formula} a={a:.2f}: {e}", level="WARN")

def generate_ternary_hexagonal_derivates(species_list: List[str]):
    """10) 六方晶由来 (DO₁₉, NiAs 派生) の三元化"""
    lattice_constants_a = np.linspace(2.5, 4.0, 6)
    ca_ratios = np.linspace(1.2, 1.8, 4)
    log("Generating candidates (Ternary Hexagonal derivatives)...", level="DEBUG")
    if len(species_list) < 3: return

    for (el_maj, el_min1, el_min2), a, ca_ratio in product(permutations(species_list, 3), lattice_constants_a, ca_ratios):
         c = a * ca_ratio
         # DO19 (A3B) based
         try:
             formula = f"{el_maj}3{el_min1}"; name_base = f"{formula}_DO19_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying DO19 base: {name_base}", level="DEBUG")
             atoms = ase_crystal([el_maj, el_min1], basis=[(0.833, 0.667, 0.25), (0.333, 0.667, 0.75)], spacegroup=194, cellpar=[a, a, c, 90, 90, 120], primitive_cell=False, onduplicates='warn')
             if atoms and len(atoms) == 8:
                  atoms.set_chemical_symbols([el_maj]*6 + [el_min1]*2); log(f"DEBUG: Generated DO19 base {name_base}", level="DEBUG")
                  atoms_maj_doped = atoms.copy(); atoms_maj_doped[0].symbol = el_min2; name = f"{name_base}_dopedMaj_{el_min2}"; log(f"DEBUG: Trying DO19 derived: {name}", level="DEBUG"); yield atoms_maj_doped, name; log(f"DEBUG: Generated DO19 derived: {name}", level="DEBUG")
             else: log(f"DEBUG: Failed DO19 base {name_base}", level="DEBUG")
         except Exception as e: log(f"WARN: Failed generating DO19 ternary for {formula} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")
         # NiAs (AB) based
         try:
             name_base = f"{el_maj}{el_min1}_NiAs_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying NiAs base: {name_base}", level="DEBUG")
             atoms = ase_crystal([el_maj, el_min1], basis=[(0, 0, 0), (1/3, 2/3, 1/4)], spacegroup=194, cellpar=[a, a, c, 90, 90, 120], onduplicates='warn')
             if atoms and (len(atoms) == 2 or len(atoms) == 4) :
                 if len(atoms) == 4: atoms.set_chemical_symbols([el_maj]*2 + [el_min1]*2)
                 else: atoms.set_chemical_symbols([el_maj, el_min1])
                 log(f"DEBUG: Generated NiAs base {name_base}", level="DEBUG")
                 atoms_doped = atoms.copy(); atoms_doped[0].symbol = el_min2; name = f"{name_base}_doped_{el_min2}"; log(f"DEBUG: Trying NiAs derived: {name}", level="DEBUG"); yield atoms_doped, name; log(f"DEBUG: Generated NiAs derived: {name}", level="DEBUG")
             else: log(f"DEBUG: Failed NiAs base {name_base}", level="DEBUG")
         except Exception as e: log(f"WARN: Failed generating NiAs ternary for {el_maj}{el_min1} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")

def generate_perovskite_analogues(species_list: List[str]):
    """11) (反)ペロブスカイト型 金属類推構造"""
    lattice_constants = np.linspace(3.2, 4.2, 8)
    log("Generating candidates ((Anti-)Perovskite Metallic Analogues)...", level="DEBUG")
    if len(species_list) < 3: return

    for (elA, elB, elX), a in product(permutations(species_list, 3), lattice_constants):
        # Anti-Perovskite A3B type
        try:
            name = f"{elA}3{elB}_AntiPerovskite_a{a:.2f}"; log(f"DEBUG: Trying Anti-Perovskite analogue: {name}", level="DEBUG")
            atoms = ase_crystal([elA, elB], basis=[(0.5, 0.5, 0), (0, 0, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if atoms and len(atoms) == 4: atoms.set_chemical_symbols([elA]*3 + [elB]*1); log(f"DEBUG: Generated Anti-Perovskite: {name}", level="DEBUG"); yield atoms, name
            else: log(f"DEBUG: Failed Anti-Perovskite {name}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed Anti-Perovskite analogue {name}: {e}", level="WARN")
        # Perovskite AB3 type
        try:
            name = f"{elA}{elB}3_Perovskite_a{a:.2f}"; log(f"DEBUG: Trying Perovskite analogue: {name}", level="DEBUG")
            atoms = ase_crystal([elA, elB], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if atoms and len(atoms) == 4: atoms.set_chemical_symbols([elA]*1 + [elB]*3); log(f"DEBUG: Generated Perovskite analogue: {name}", level="DEBUG"); yield atoms, name
            else: log(f"DEBUG: Failed Perovskite analogue {name}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed Perovskite analogue {name}: {e}", level="WARN")

def generate_ternary_laves_candidates(species_list: List[str]):
    """12) ラーベス相 (C14/C15) の三元化"""
    lattice_constants = np.linspace(4.0, 8.0, 8)
    log("Generating candidates (Ternary Laves Phases, AB2 derived)...", level="DEBUG")
    if len(species_list) < 3: return

    for (elA, elB, elC), a in product(permutations(species_list, 3), lattice_constants):
        # C15 (MgCu2 type, Cubic) derived
        try:
            stoich_base = f'{elA}{elB}2'; name_base = f"{stoich_base}_C15_a{a:.2f}"; log(f"DEBUG: Trying C15 base: {name_base}", level="DEBUG")
            atoms = bulk(stoich_base, 'C15', a=a)
            if atoms and len(atoms) >= 8: # Check conventional cell size (24) or primitive (8)
                 log(f"DEBUG: Generated C15 base {name_base}", level="DEBUG")
                 atoms_doped = atoms.copy(); b_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == elB]
                 if b_sites: atoms_doped[b_sites[0]].symbol = elC; name = f"{elA}{elB}{elC}_C15derived_a{a:.2f}"; log(f"DEBUG: Trying C15 derived: {name}", level="DEBUG"); yield atoms_doped, name; log(f"DEBUG: Generated C15 derived: {name}", level="DEBUG")
            else: log(f"DEBUG: Failed C15 base {name_base}", level="DEBUG")
        except ValueError as ve:
             if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk skip C15 base", level="DEBUG")
             else: log(f"WARN: Failed C15 ternary base {stoich_base} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed generating C15 ternary {stoich_base} a={a:.2f}: {e}", level="WARN")
        # C14 (MgZn2 type, Hexagonal) derived
        try:
            stoich_base = f'{elA}{elB}2'; ca_ratio = 1.633; name_base = f"{stoich_base}_C14_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying C14 base: {name_base}", level="DEBUG")
            atoms = bulk(stoich_base, 'C14', a=a, c=a*ca_ratio)
            if atoms and len(atoms) >= 6: # Check conventional cell size (12) or primitive (6)
                 log(f"DEBUG: Generated C14 base {name_base}", level="DEBUG")
                 atoms_doped = atoms.copy(); b_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == elB]
                 if b_sites: atoms_doped[b_sites[0]].symbol = elC; name = f"{elA}{elB}{elC}_C14derived_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying C14 derived: {name}", level="DEBUG"); yield atoms_doped, name; log(f"DEBUG: Generated C14 derived: {name}", level="DEBUG")
            else: log(f"DEBUG: Failed C14 base {name_base}", level="DEBUG")
        except ValueError as ve:
             if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk skip C14 base", level="DEBUG")
             else: log(f"WARN: Failed C14 ternary base {stoich_base} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed generating C14 ternary {stoich_base} a={a:.2f}: {e}", level="WARN")

# --- ▼▼▼ 並列処理のためのワーカー関数 ▼▼▼ ---
def worker_process_candidate(args_tuple: Tuple[Atoms, str, Dict, Optional[Set[str]], bool]) -> Optional[Tuple[float, str, Atoms, List[str]]]:
    """
    単一の候補構造を処理するワーカー関数。
    緩和(オプション)、スコアリングを行い、結果を返す。
    エラー発生時は None を返す。
    """
    atoms, name, target_motifs, required_elements, perform_relaxation = args_tuple
    warnings = [] # この処理中の警告を収集

    if not atoms or len(atoms) == 0:
        return None # 無効な入力

    structure_elements = set(atoms.get_chemical_symbols())
    # --- 必須元素チェックを明確化 ---
    if required_elements is not None:
        missing_elements = required_elements - structure_elements
        if missing_elements:
            # この print は通常コンソールには出ませんが、デバッグ用に残します
            # print(f"[Worker Debug] Skipping {name} - missing required elements {missing_elements}")
            return None # 必須元素がなければここで None を返して終了

    relaxed_atoms = atoms.copy()
    relaxation_successful = True

    if perform_relaxation:
        try:
            compatible_elements = all(el in atomic_numbers and atomic_numbers[el] in covalent_radii for el in structure_elements)
            if compatible_elements:
                relaxed_atoms.calc = LennardJones()
                uf = ExpCellFilter(relaxed_atoms)
                # BFGSのログはオフにする
                opt_logfile = io.StringIO() # ログをメモリに書き出す (捨てる)
                opt = BFGS(uf, logfile=opt_logfile)
                opt.run(fmax=1.0, steps=15) # ステップ数を制限
        except Exception as e_relax:
            warnings.append(f"LJ relaxation failed for {name}: {str(e_relax)}. Scoring unrelaxed structure.")
            relaxed_atoms = atoms # 緩和失敗時は元の構造を使用
            relaxation_successful = False

    try:
        # --- score_structure 呼び出しから relevant_elements 引数を削除 ---
        score = score_structure(relaxed_atoms, target_motifs, name)
        # --- ▲▲▲ ---
        # スコアが非常に低い場合 (近接ペナルティが大きいなど) も結果として返す
        return score, name, relaxed_atoms, warnings
    except Exception as e_score:
        # スコアリング中にエラーが発生した場合
        warnings.append(f"Scoring failed for {name}: {str(e_score)}. Relaxation success: {relaxation_successful}")
        return None # エラーが発生した場合はNoneを返す
# --- ▲▲▲ ワーカー関数ここまで ▲▲▲ ---

# --- main 関数 ---
def main():
    parser = argparse.ArgumentParser(description="Design surrogate structures to match key motifs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory containing key_motifs.json.")
    parser.add_argument('--parallel', action='store_true', help="Enable parallel processing for template scoring.")
    parser.add_argument('--no-relax', action='store_true', help="Skip LJ relaxation step during template scoring.")
    args = parser.parse_args()

    score_log_path = args.checkpoint_dir / "template_scores.log"
    saved_files_count = 0

    try:
        score_log_path.parent.mkdir(parents=True, exist_ok=True)
        with io.open(score_log_path, 'w', encoding='utf-8') as score_log_file_handle:
            log(f"Logging all template scores to: {score_log_path}", file_handle=score_log_file_handle)
            log("Using scoring function 'score_structure' based on the formula:", file_handle=score_log_file_handle)
            log("  Score(S) = [ Σ_{m_d} Count(m_d, S) * Score(m_d) + Σ_{m_a} Count(m_a, S) * Score(m_a) ] - Penalty(S)", file_handle=score_log_file_handle)

            # --- 設定とモチーフの読み込み ---
            key_motifs_path = args.checkpoint_dir / "key_motifs.json"
            output_dir = args.checkpoint_dir / "dft_candidates"
            output_dir.mkdir(parents=True, exist_ok=True)
            if not key_motifs_path.exists(): raise FileNotFoundError(f"key_motifs.json not found in '{args.checkpoint_dir}'. Run extract_key_motifs.py first.")
            with open(key_motifs_path, 'r', encoding='utf-8') as f: target_motifs = json.load(f)

            config_used_path = args.checkpoint_dir / "config_used.json"
            if not config_used_path.exists(): raise FileNotFoundError(f"config_used.json not found in '{args.checkpoint_dir}'.")
            with open(config_used_path, 'r', encoding='utf-8') as f: config_data = json.load(f)
            SPECIES = config_data.get('SPECIES', [])
            if not SPECIES: raise ValueError("SPECIES not defined in config_used.json.")
            log(f"Target species from config: {SPECIES}", "INFO", file_handle=score_log_file_handle)

            # モチーフから必須元素を特定
            required_elements = set()
            for motif in target_motifs.get("target_distances", []): required_elements.update(motif["pair"].split('-'))
            for motif in target_motifs.get("target_angles", []): required_elements.update(motif["triplet"].replace('(','').replace(')','').split('-'))
            log(f"Required elements based on key motifs: {required_elements}", "INFO", file_handle=score_log_file_handle)

            # --- CPU使用率に基づいてプロセス数を決定 ---
            try:
                cpu_ratio = float(config_data.get('CPU_USAGE_RATIO', 0.8))
                if not (0.0 < cpu_ratio <= 1.0): cpu_ratio = 0.8; log("CPU_USAGE_RATIO out of range. Using 0.8.", level="WARN", file_handle=score_log_file_handle)
                available_cpus = cpu_count()
                num_workers = max(1, math.floor(available_cpus * cpu_ratio))
                log(f"Using {num_workers} worker processes (CPU_USAGE_RATIO={cpu_ratio}, CPUs={available_cpus}).", "INFO", file_handle=score_log_file_handle)
            except Exception as e_cpu: num_workers = 1; log(f"Could not determine CPU count: {e_cpu}. Using 1 worker.", level="WARN", file_handle=score_log_file_handle)

            use_parallel = args.parallel
            perform_relaxation = not args.no_relax
            log(f"Parallel processing: {'Enabled' if use_parallel else 'Disabled'}", "INFO", file_handle=score_log_file_handle)
            log(f"LJ Relaxation: {'Enabled' if perform_relaxation else 'Disabled'}", "INFO", file_handle=score_log_file_handle)

            log("Starting surrogate structure design and search...", file_handle=score_log_file_handle)

            # --- Step 1: テンプレート探索 ---
            best_structure_template: Optional[Atoms] = None
            best_score_template: float = -np.inf
            best_name_template: str = ""

            candidate_generators = [ # 更新されたリスト
                generate_elemental_candidates,
                generate_simple_prototype_candidates,
                generate_intermetallic_candidates, # Contains Heusler, Inverse Heusler now
                generate_specific_ternary_phases, # Added specific Al-Fe-Pt phases
                generate_tcp_candidates,
                generate_laves_candidates,
                generate_doped_alloy_candidates, # Modified for multi-doping
                generate_orthorhombic_candidates,
                generate_ternary_fcc_derivates,
                generate_ternary_b2_derivates,
                generate_ternary_hexagonal_derivates,
                generate_perovskite_analogues,
                generate_ternary_laves_candidates,
                generate_strained_candidates, # Added strained structures
            ]

            log("Step 1: Searching all crystal templates...", "INFO", file_handle=score_log_file_handle)

            all_candidates_args = []
            total_generated = 0
            log("  Generating candidate arguments...", "INFO", file_handle=score_log_file_handle)
            for generator_func_ref in candidate_generators:
                generator_name = generator_func_ref.__name__.replace('generate_', '').replace('_candidates', '')
                try:
                    generator_instance = generator_func_ref(SPECIES)
                    count_gen = 0
                    for atoms, name in generator_instance:
                        if atoms and len(atoms) > 0:
                            # ワーカー関数に渡す引数タプル (required_elements を含める)
                            args_tuple = (atoms, name, target_motifs, required_elements, perform_relaxation)
                            all_candidates_args.append(args_tuple)
                            count_gen += 1
                    total_generated += count_gen
                    log(f"    Generated {count_gen} from {generator_name}", "DEBUG", file_handle=score_log_file_handle)
                except Exception as gen_e: log(f"Error during generation for {generator_name}: {gen_e}", "ERROR", file_handle=score_log_file_handle)

            log(f"  Total candidates generated: {total_generated}. Starting scoring...", "INFO", file_handle=score_log_file_handle)
            score_log_file_handle.flush()

            scored_candidates = 0
            processed_results = []

            if use_parallel and num_workers > 1 and total_generated > 0:
                # --- 並列処理 ---
                with Pool(processes=num_workers) as pool:
                    results_iterator = pool.imap_unordered(worker_process_candidate, all_candidates_args)
                    for result in tqdm(results_iterator, total=total_generated, desc="Scoring templates (parallel)"):
                        if result is not None:
                             processed_results.append(result)
                             scored_candidates += 1 # 正常にスコアリングされたものをカウント
                             _, _, _, warnings = result
                             if warnings: [log(f"Worker Warn: {w}", "WARN", score_log_file_handle) for w in warnings]
            else:
                # --- 逐次処理 ---
                for args_tuple in tqdm(all_candidates_args, desc="Scoring templates (sequential)"):
                    result = worker_process_candidate(args_tuple)
                    if result is not None:
                        processed_results.append(result)
                        scored_candidates += 1 # 正常にスコアリングされたものをカウント
                        _, _, _, warnings = result
                        if warnings: [log(f"Worker Warn: {w}", "WARN", score_log_file_handle) for w in warnings]

            # --- 結果の集計 ---
            log(f"  Finished scoring. Processing {len(processed_results)} valid results...", "INFO", file_handle=score_log_file_handle)
            for score, name, relaxed_atoms, _ in processed_results:
                score_log_file_handle.write(f"Candidate: {name}, Score: {score:.4f}\n")
                if score > best_score_template:
                    best_score_template = score
                    best_structure_template = relaxed_atoms.copy()
                    best_name_template = name
                    log(f"  ** New best TEMPLATE: {best_name_template} (Score: {best_score_template:.4f}) **", "INFO", file_handle=score_log_file_handle)

            log(f"Finished templates. Generated: {total_generated}, Scored (met criteria): {scored_candidates}.", "INFO", file_handle=score_log_file_handle)
            if best_structure_template: log(f"Best template score: {best_score_template:.4f} ({best_name_template})", "INFO", file_handle=score_log_file_handle)
            else: log("No suitable template structure found.", "WARN", file_handle=score_log_file_handle)


            # --- Step 2: クラスター生成 (変更なし) ---
            log("Step 2: Building and scoring cluster...", "INFO", file_handle=score_log_file_handle)
            cluster_structure: Optional[Atoms] = None; cluster_name: str = ""; cluster_score: float = -np.inf
            all_motifs = target_motifs.get("target_distances", []) + target_motifs.get("target_angles", [])
            if not all_motifs: log("No key motifs found. Cannot generate cluster.", level="WARN", file_handle=score_log_file_handle)
            else:
                 all_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
                 try:
                     generated_cluster_structure, generated_cluster_name = build_cluster_from_motifs(all_motifs[:10], max_atoms=30)
                     if generated_cluster_structure and len(generated_cluster_structure) > 0:
                         cluster_structure = generated_cluster_structure.copy()
                         cluster_name = generated_cluster_name
                         # --- score_structure 呼び出しから relevant_elements 引数を削除 ---
                         cluster_score = score_structure(cluster_structure, target_motifs, cluster_name)
                         # --- ▲▲▲ ---
                         log(f"  - Generated Cluster: '{cluster_name}', Score: {cluster_score:.4f}", level="INFO", file_handle=score_log_file_handle)
                         score_log_file_handle.write(f"Candidate (Cluster): {cluster_name}, Score: {cluster_score:.4f}\n")
                     else: log("Cluster generation failed.", level="WARN", file_handle=score_log_file_handle)
                 except Exception as e_build_cluster: log(f"Failed cluster build/score: {e_build_cluster}", level="ERROR", file_handle=score_log_file_handle)


            # --- Step 3: 構造の保存 (変更なし) ---
            log("Step 3: Saving candidate structure(s)...", "INFO", file_handle=score_log_file_handle)
            structures_to_save = []
            if best_structure_template is not None: structures_to_save.append({ "atoms": best_structure_template, "name": best_name_template, "score": best_score_template, "type": "template" })
            else: log("No best template to save.", level="WARN", file_handle=score_log_file_handle)
            if cluster_structure is not None: structures_to_save.append({ "atoms": cluster_structure, "name": cluster_name, "score": cluster_score, "type": "cluster" })
            else: log("No cluster to save.", level="WARN", file_handle=score_log_file_handle)

            if not structures_to_save: log("No structures available to save.", level="ERROR", file_handle=score_log_file_handle)
            else:
                log(f"Attempting to save {len(structures_to_save)} structure(s)...", "INFO", file_handle=score_log_file_handle)
                for candidate in structures_to_save:
                    final_atoms = candidate["atoms"]; original_name = candidate["name"]; structure_type = candidate["type"]; score = candidate["score"]
                    safe_name = "".join(c if c.isalnum() or c in ['-', '_'] else '_' for c in original_name)[:80]
                    output_poscar_path = output_dir / f"best_{structure_type}_{safe_name}.poscar"
                    try:
                        all_dists_final = final_atoms.get_all_distances(mic=True); symbols_final = final_atoms.get_chemical_symbols(); too_close_final = False
                        for i, j in combinations(range(len(final_atoms)), 2):
                            min_allowed_dist_final = (get_covalent_radius(symbols_final[i]) + get_covalent_radius(symbols_final[j])) * 0.80
                            if all_dists_final[i, j] < min_allowed_dist_final:
                                log(f"Warning: Atoms {i}({symbols_final[i]})-{j}({symbols_final[j]}) close ({all_dists_final[i, j]:.3f} Å < {min_allowed_dist_final:.3f}Å) in final '{structure_type}' {original_name}.", "WARN", score_log_file_handle); too_close_final = True

                        write(output_poscar_path, final_atoms, format='vasp', vasp5=True, sort=True, direct=True)
                        log(f"Saved '{structure_type}' ('{original_name}', Score: {score:.4f}) to: {output_poscar_path}", "INFO", file_handle=score_log_file_handle)
                        print(f"\n>>>> Next Action: Perform DFT relaxation on:\n{output_poscar_path.resolve()}\n")
                        score_log_file_handle.write(f"\n>>>> Next Action: DFT relaxation on:\n{output_poscar_path.resolve()}\n")
                        if too_close_final: print(f">>>> Warning: Structure has close atoms.\n"); score_log_file_handle.write(">>>> Warning: Structure has close atoms.\n")
                        saved_files_count += 1
                    except Exception as e_write: log(f"Error saving POSCAR for '{structure_type}' {original_name}: {e_write}", level="ERROR", file_handle=score_log_file_handle)

            if saved_files_count == 0: log("No POSCAR files saved.", level="ERROR", file_handle=score_log_file_handle)
            else: log(f"Successfully saved {saved_files_count} POSCAR file(s).", "INFO", file_handle=score_log_file_handle)

        log(f"Score log saved to {score_log_path}")

    # (エラー処理部分は変更なし)
    except (IOError, FileNotFoundError, ValueError) as e_setup:
        log(f"Setup error: {e_setup}", level="ERROR"); sys.exit(1)
    except Exception as e_unexpected:
        log(f"Unexpected error: {e_unexpected}\n{traceback.format_exc()}", level="ERROR"); sys.exit(1)

    if saved_files_count == 0:
         log("Script finished, but no POSCAR files were saved.", level="ERROR"); sys.exit(1)

if __name__ == '__main__':
    main()