#!/usr/bin/env bash
set -euo pipefail

# Configurable paths (override via env if needed)
BASE_IMG_DIR="${DETECTION_BASE_DIR:-./detection}"
BASE_MERGE_DIR="${DETECT_MERGE_BASE_DIR:-./detect_merge}"

seqs=("c001" "c002" "c003" "c004")

for seq in "${seqs[@]}"; do
    python detection_result_save.py \
        --seqs "$seq" \
        --base-img-dir "$BASE_IMG_DIR" \
        --base-merge-dir "$BASE_MERGE_DIR" \
        --input-label-subdir labels_corrected_final \
        --output-label-subdir labels_filtered

    python detection_crop_tool.py \
        --seqs "$seq" \
        --base-img-dir "$BASE_IMG_DIR" \
        --base-merge-dir "$BASE_MERGE_DIR" \
        --input-label-subdir labels_filtered \
        --output-dets-subdir dets_sct2det
done
