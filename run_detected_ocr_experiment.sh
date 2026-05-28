#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_DIR="${DATASET_DIR:-dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/experiments}"
DET_WEIGHT="${DET_WEIGHT:-${OUTPUT_ROOT}/detect_train/plate/weights/best.pt}"
DETECTED_OCR_DIR="${DETECTED_OCR_DIR:-${OUTPUT_ROOT}/ocr_detected_w224}"
DETECTED_OCR_CONF="${DETECTED_OCR_CONF:-0.25}"
DETECTED_OCR_FALLBACK="${DETECTED_OCR_FALLBACK:-gt}"
DETECTED_OCR_BATCH="${DETECTED_OCR_BATCH:-64}"
CRNN_EPOCHS="${CRNN_EPOCHS:-50}"
OCR_BATCH="${OCR_BATCH:-64}"
OCR_NUM_WORKERS="${OCR_NUM_WORKERS:-8}"
OCR_LR="${OCR_LR:-0.001}"
OCR_IMG_WIDTH="${OCR_IMG_WIDTH:-224}"
OCR_IMG_HEIGHT="${OCR_IMG_HEIGHT:-48}"
OCR_DECODE_METHOD="${OCR_DECODE_METHOD:-beam}"
OCR_BEAM_WIDTH="${OCR_BEAM_WIDTH:-10}"
OCR_PLATE_MODE="${OCR_PLATE_MODE:-green8}"
OCR_EARLY_STOP_START="${OCR_EARLY_STOP_START:-35}"
OCR_EARLY_STOP_PATIENCE="${OCR_EARLY_STOP_PATIENCE:-5}"
DEVICE="${DEVICE:-cpu}"
OCR_DEVICE="${OCR_DEVICE:-${DEVICE}}"
OCR_DEVICE_SPEC="${OCR_DEVICE}"
OCR_WORLD_SIZE=1
OCR_BATCH_PER_PROC="${OCR_BATCH}"
PIPELINE_DEVICE="${PIPELINE_DEVICE:-${DEVICE}}"
PIPELINE_CONF="${PIPELINE_CONF:-0.25}"
PIPELINE_TTA="${PIPELINE_TTA:-tight,left_pad,right_pad,vertical_pad}"
REPORT_DIR="${OUTPUT_ROOT}/reports"
PIPELINE_VIS_DIR="${OUTPUT_ROOT}/pipeline_vis"
DETECTED_OCR_WEIGHT="${OUTPUT_ROOT}/ocr_weights/detected_bbox_green8.pth"

if [[ "${OCR_DEVICE_SPEC}" =~ ^[0-9]+$ ]]; then
  OCR_DEVICE="cuda:${OCR_DEVICE_SPEC}"
elif [[ "${OCR_DEVICE_SPEC}" =~ ^[0-9]+(,[0-9]+)+$ ]]; then
  OCR_WORLD_SIZE="$(awk -F',' '{print NF}' <<< "${OCR_DEVICE_SPEC}")"
  OCR_BATCH_PER_PROC="$(( (OCR_BATCH + OCR_WORLD_SIZE - 1) / OCR_WORLD_SIZE ))"
  OCR_DEVICE="cuda:${OCR_DEVICE_SPEC%%,*}"
fi

mkdir -p "${REPORT_DIR}" "${PIPELINE_VIS_DIR}" "${OUTPUT_ROOT}/ocr_weights"

run() {
  echo
  echo "[RUN] $*"
  "$@"
}

train_ocr() {
  if [[ "${OCR_WORLD_SIZE}" -gt 1 ]]; then
    echo "[OCR] device spec=${OCR_DEVICE_SPEC} world_size=${OCR_WORLD_SIZE} global_batch=${OCR_BATCH} per_proc_batch=${OCR_BATCH_PER_PROC}"
    run "${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node "${OCR_WORLD_SIZE}" \
      src/recognition/train_crnn.py "$@"
  else
    echo "[OCR] device=${OCR_DEVICE} batch=${OCR_BATCH_PER_PROC}"
    run "${PYTHON_BIN}" src/recognition/train_crnn.py "$@"
  fi
}

COMMON_OCR_ARGS=(
  --epochs "${CRNN_EPOCHS}"
  --batch-size "${OCR_BATCH_PER_PROC}"
  --lr "${OCR_LR}"
  --num-workers "${OCR_NUM_WORKERS}"
  --device "${OCR_DEVICE}"
  --img-width "${OCR_IMG_WIDTH}"
  --img-height "${OCR_IMG_HEIGHT}"
  --decode-method "${OCR_DECODE_METHOD}"
  --beam-width "${OCR_BEAM_WIDTH}"
  --plate-mode "${OCR_PLATE_MODE}"
  --early-stop-start "${OCR_EARLY_STOP_START}"
  --early-stop-patience "${OCR_EARLY_STOP_PATIENCE}"
)

COMMON_EVAL_ARGS=(
  --device "${OCR_DEVICE}"
  --img-width "${OCR_IMG_WIDTH}"
  --img-height "${OCR_IMG_HEIGHT}"
  --decode-method "${OCR_DECODE_METHOD}"
  --beam-width "${OCR_BEAM_WIDTH}"
  --plate-mode "${OCR_PLATE_MODE}"
)

COMMON_PIPELINE_ARGS=(
  --conf "${PIPELINE_CONF}"
  --device "${PIPELINE_DEVICE}"
  --img-width "${OCR_IMG_WIDTH}"
  --img-height "${OCR_IMG_HEIGHT}"
  --decode-method "${OCR_DECODE_METHOD}"
  --beam-width "${OCR_BEAM_WIDTH}"
  --plate-mode "${OCR_PLATE_MODE}"
  --ocr-tta "${PIPELINE_TTA}"
)

echo "[1/6] Build OCR dataset from detector boxes"
run "${PYTHON_BIN}" src/data/build_detected_ocr_dataset.py \
  --dataset "${DATASET_DIR}" \
  --det-weight "${DET_WEIGHT}" \
  --output "${DETECTED_OCR_DIR}" \
  --report "${REPORT_DIR}/detected_ocr_dataset_report.md" \
  --summary-json "${REPORT_DIR}/detected_ocr_dataset_summary.json" \
  --conf "${DETECTED_OCR_CONF}" \
  --device "${PIPELINE_DEVICE}" \
  --batch-size "${DETECTED_OCR_BATCH}" \
  --width "${OCR_IMG_WIDTH}" \
  --height "${OCR_IMG_HEIGHT}" \
  --fallback "${DETECTED_OCR_FALLBACK}"

echo "[2/6] Train CRNN on detector-box OCR crops"
train_ocr \
  --train-label "${DETECTED_OCR_DIR}/train_labels.txt" \
  --val-label "${DETECTED_OCR_DIR}/val_labels.txt" \
  --output "${DETECTED_OCR_WEIGHT}" \
  "${COMMON_OCR_ARGS[@]}"

echo "[3/6] Evaluate OCR on detector-box test crops"
run "${PYTHON_BIN}" src/analysis/evaluate_ocr.py \
  --weight "${DETECTED_OCR_WEIGHT}" \
  --label-file "${DETECTED_OCR_DIR}/test_labels.txt" \
  --name detected_bbox_green8 \
  --predictions "${REPORT_DIR}/detected_bbox_green8_ocr_predictions.json" \
  --report "${REPORT_DIR}/detected_bbox_green8_ocr_report.md" \
  --summary-json "${REPORT_DIR}/detected_bbox_green8_ocr_summary.json" \
  --cases-csv "${REPORT_DIR}/detected_bbox_green8_ocr_cases.csv" \
  "${COMMON_EVAL_ARGS[@]}"

echo "[4/6] Run end-to-end pipeline without rule correction"
run "${PYTHON_BIN}" src/pipeline/infer_pipeline.py \
  --image-dir "${DATASET_DIR}/test" \
  --det-weight "${DET_WEIGHT}" \
  --rec-weight "${DETECTED_OCR_WEIGHT}" \
  --output-dir "${PIPELINE_VIS_DIR}/detected_bbox_green8_no_rule" \
  --report "${REPORT_DIR}/detected_bbox_green8_no_rule_report.md" \
  --summary-json "${REPORT_DIR}/detected_bbox_green8_no_rule_summary.json" \
  --cases-csv "${REPORT_DIR}/detected_bbox_green8_no_rule_cases.csv" \
  --experiment-name detected_bbox_green8_no_rule \
  --no-rule-correct \
  "${COMMON_PIPELINE_ARGS[@]}"

echo "[5/6] Run end-to-end pipeline with beam + green8 decoding"
run "${PYTHON_BIN}" src/pipeline/infer_pipeline.py \
  --image-dir "${DATASET_DIR}/test" \
  --det-weight "${DET_WEIGHT}" \
  --rec-weight "${DETECTED_OCR_WEIGHT}" \
  --output-dir "${PIPELINE_VIS_DIR}/detected_bbox_green8_rule" \
  --report "${REPORT_DIR}/detected_bbox_green8_rule_report.md" \
  --summary-json "${REPORT_DIR}/detected_bbox_green8_rule_summary.json" \
  --cases-csv "${REPORT_DIR}/detected_bbox_green8_rule_cases.csv" \
  --experiment-name detected_bbox_green8_rule \
  "${COMMON_PIPELINE_ARGS[@]}"

echo "[6/6] Compare detector-box experiments"
COMPARE_ARGS=(
  --item "detected_bbox_green8_no_rule=${REPORT_DIR}/detected_bbox_green8_no_rule_summary.json"
  --item "detected_bbox_green8_rule=${REPORT_DIR}/detected_bbox_green8_rule_summary.json"
)
if [[ -f "${REPORT_DIR}/detected_bbox_pipeline_rule_summary.json" ]]; then
  COMPARE_ARGS+=(--item "detected_bbox_pipeline_rule=${REPORT_DIR}/detected_bbox_pipeline_rule_summary.json")
fi
if [[ -f "${REPORT_DIR}/final_pipeline_rule_pipeline_summary.json" ]]; then
  COMPARE_ARGS+=(--item "final_pipeline_rule=${REPORT_DIR}/final_pipeline_rule_pipeline_summary.json")
fi
run "${PYTHON_BIN}" src/analysis/compare_experiments.py \
  "${COMPARE_ARGS[@]}" \
  --output "${REPORT_DIR}/detected_bbox_green8_pipeline_comparison.md"

echo
echo "Done."
echo "Detected OCR weight: ${DETECTED_OCR_WEIGHT}"
echo "Reports: ${REPORT_DIR}"
