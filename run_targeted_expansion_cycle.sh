#!/bin/bash

# ======================================================================
# run_targeted_expansion_cycle.sh
#
# ターゲット・ドリブンな訓練データ拡張のサイクルを自動実行する統括スクリプト。
# 実行フロー:
# 1. HDNNPモデルの学習
# 2. テストデータでの推論と外挿検知
# 3. 訓練/テストデータ間の構造的被覆ギャップの分析
# 4. 外挿原子と被覆ギャップから「キーモチーフ」を自動抽出
# 5. キーモチーフを再現する最適な代理構造を自動設計
# ======================================================================

# --- 安全設定 ---
set -uo pipefail

# --- 設定セクション ---
# このスクリプトが置かれているディレクトリを基準にプロジェクトルートを設定
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT="${SCRIPT_DIR}" # 親ディレクトリをプロジェクトルートとする -> 修正点: '..'を削除

# --- [新規] プロジェクトルートの検証 ---
if [ ! -f "${PROJECT_ROOT}/hdnnp/config.py" ]; then
    echo "エラー: プロジェクトルートの検出に失敗しました。" >&2
    echo "PROJECT_ROOTが \"${PROJECT_ROOT}\" に設定されていますが、hdnnp/config.py が見つかりません。" >&2
    echo "このスクリプトは、'hdnnp'や'scripts'ディレクトリが含まれるプロジェクトのルートディレクトリに配置してください。" >&2
    exit 1
fi

# 結果を保存するベースディレクトリ
EXPERIMENTS_BASE_DIR="${PROJECT_ROOT}/expansion_cycles"

# --- 1つの実験サイクルを実行する関数 ---
run_expansion_cycle() {
    # パラメータ設定
    # 必要に応じて、run_train.pyに渡すパラメータをここで定義・変更できます
    RCUT=${1:-4.0}
    HIDDEN=${2:-"20 20"}
    ALPHA_E=${3:-1.0}
    BETA_F=${4:-1.0}

    # 実行名と出力ディレクトリの生成
    TIMESTAMP=$(date "+%Y%m%d_%H%M")
    RUN_NAME="cycle_${TIMESTAMP}_Rc${RCUT//./p}"
    OUTPUT_DIR="${EXPERIMENTS_BASE_DIR}/${RUN_NAME}"
    LOG_FILE="${OUTPUT_DIR}/cycle_run.log"
    mkdir -p "${OUTPUT_DIR}"

    # --- 実行ブロック (teeコマンドでコンソールとログファイル両方に出力) ---
    {
        echo "========================================================================"
        echo "--- Starting Targeted Expansion Cycle: ${RUN_NAME}"
        echo "--- Output Directory:   ${OUTPUT_DIR}"
        echo "--- Log File:           ${LOG_FILE}"
        echo "========================================================================"

        # --- Step 1: HDNNPモデルの学習 ---
        echo ""
        echo "--- [Step 1/5] Running Training..."
        python "${PROJECT_ROOT}/scripts/run_train.py" \
            --R_CUT "${RCUT}" \
            --HIDDEN_LAYERS ${HIDDEN} \
            --LOSS_ALPHA_E "${ALPHA_E}" \
            --LOSS_BETA_F "${BETA_F}" \
            --CHECKPOINT_DIR "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! FAILED: Training failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Training finished successfully."

        # --- Step 2: 推論と外挿原子の特定 ---
        echo ""
        echo "--- [Step 2/5] Running Inference and Diagnosing Outliers..."
        # run_infer.pyは標準出力にログを出すため、それをリダイレクトして保存
        python "${PROJECT_ROOT}/scripts/run_infer.py" --CHECKPOINT_DIR "${OUTPUT_DIR}" > "${OUTPUT_DIR}/infer.log" 2>&1
        if [ $? -ne 0 ]; then echo "!!! FAILED: Inference failed for ${RUN_NAME}"; exit 1; fi
        
        # infer.logをパースしてoutliers.csvを作成
        python "${PROJECT_ROOT}/scripts/diagnose_outliers.py" --checkpoint-dir "${OUTPUT_DIR}" --log-file "${OUTPUT_DIR}/infer.log"
        if [ $? -ne 0 ]; then echo "!!! FAILED: Outlier diagnosis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Inference and outlier diagnosis finished successfully."

        # --- Step 3: 訓練データの被覆ギャップ分析 ---
        echo ""
        echo "--- [Step 3/5] Analyzing Training Coverage Gaps..."
        python "${PROJECT_ROOT}/scripts/analyze_coverage_gaps.py" --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! FAILED: Coverage gap analysis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Coverage gap analysis finished successfully."

        # --- Step 4: キーモチーフの抽出 ---
        echo ""
        echo "--- [Step 4/5] Extracting Key Motifs..."
        python "${PROJECT_ROOT}/scripts/extract_key_motifs.py" --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! FAILED: Key motif extraction failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Key motif extraction finished successfully."

        # --- Step 5: 代理構造の設計 ---
        echo ""
        echo "--- [Step 5/5] Designing Surrogate Structure..."
        python "${PROJECT_ROOT}/scripts/design_surrogate_structures.py" --checkpoint-dir "${OUTPUT_DIR}" --parallel
        if [ $? -ne 0 ]; then echo "!!! FAILED: Surrogate structure design failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Surrogate structure design finished successfully."

        echo ""
        echo "========================================================================"
        echo "--- Expansion Cycle ${RUN_NAME} Completed ---"
        echo ""
        echo "ACTION REQUIRED:"
        echo "The best surrogate structure has been generated as a POSCAR file in:"
        echo "  ${OUTPUT_DIR}/dft_candidates/"
        echo ""
        echo "Please perform DFT calculations on this structure and then manually"
        echo "add the resulting data to your training set for the next cycle."
        echo "========================================================================"

    } 2>&1 | tee "${LOG_FILE}"
}

# --- メイン実行部 ---
# スクリプトを直接実行したときに、1サイクルの分析を開始します。
# パラメータはrun_expansion_cycle関数内で直接編集するか、
# コマンドライン引数として渡すように改造することも可能です。
run_expansion_cycle

exit 0
