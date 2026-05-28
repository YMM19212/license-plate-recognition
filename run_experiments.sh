#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_DIR="${DATASET_DIR:-dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/experiments}"
YOLO_DATA_DIR="${YOLO_DATA_DIR:-${DATASET_DIR}/yolo}"
YOLO_MODEL="${YOLO_MODEL:-yolov8n.pt}"
YOLO_EPOCHS="${YOLO_EPOCHS:-50}"
CRNN_EPOCHS="${CRNN_EPOCHS:-50}"
BATCH="${BATCH:-16}"
DEVICE="${DEVICE:-cpu}"
PRIMARY_DEVICE="${DEVICE%%,*}"
DETECT_DEVICE="${DETECT_DEVICE:-${DEVICE}}"
OCR_DEVICE="${OCR_DEVICE:-${PRIMARY_DEVICE}}"
OCR_DEVICE_SPEC="${OCR_DEVICE}"
OCR_WORLD_SIZE=1
DETECT_BATCH="${DETECT_BATCH:-${BATCH}}"
OCR_BATCH="${OCR_BATCH:-${BATCH}}"
OCR_BATCH_PER_PROC="${OCR_BATCH}"
OCR_NUM_WORKERS="${OCR_NUM_WORKERS:-8}"
OCR_IMG_WIDTH="${OCR_IMG_WIDTH:-224}"
OCR_IMG_HEIGHT="${OCR_IMG_HEIGHT:-48}"
OCR_DECODE_METHOD="${OCR_DECODE_METHOD:-beam}"
OCR_BEAM_WIDTH="${OCR_BEAM_WIDTH:-10}"
OCR_PLATE_MODE="${OCR_PLATE_MODE:-green8}"
OCR_EARLY_STOP_START="${OCR_EARLY_STOP_START:-35}"
OCR_EARLY_STOP_PATIENCE="${OCR_EARLY_STOP_PATIENCE:-5}"
DETECT_WORKERS="${DETECT_WORKERS:-16}"
DETECT_CACHE="${DETECT_CACHE:-ram}"
DETECT_NO_AMP="${DETECT_NO_AMP:-1}"
DETECT_WEIGHT_OVERRIDE="${DETECT_WEIGHT_OVERRIDE:-}"
RUN_CONF_SWEEP="${RUN_CONF_SWEEP:-1}"
CONF_VALUES="${CONF_VALUES:-0.25 0.40 0.60}"
PIPELINE_CROP_STRATEGY="${PIPELINE_CROP_STRATEGY:-single}"
PIPELINE_TTA="${PIPELINE_TTA:-tight,left_pad,right_pad,vertical_pad}"

if [[ "${OCR_DEVICE_SPEC}" =~ ^[0-9]+$ ]]; then
  OCR_DEVICE="cuda:${OCR_DEVICE_SPEC}"
elif [[ "${OCR_DEVICE_SPEC}" =~ ^[0-9]+(,[0-9]+)+$ ]]; then
  OCR_WORLD_SIZE="$(awk -F',' '{print NF}' <<< "${OCR_DEVICE_SPEC}")"
  OCR_BATCH_PER_PROC="$(( (OCR_BATCH + OCR_WORLD_SIZE - 1) / OCR_WORLD_SIZE ))"
  OCR_DEVICE="cuda:${OCR_DEVICE_SPEC%%,*}"
fi

REPORT_DIR="${OUTPUT_ROOT}/reports"
DETECT_PROJECT="${OUTPUT_ROOT}/detect_train"
OCR_BBOX_DIR="${OUTPUT_ROOT}/ocr_bbox"
OCR_PERSPECTIVE_DIR="${OUTPUT_ROOT}/ocr_perspective"
OCR_WEIGHT_DIR="${OUTPUT_ROOT}/ocr_weights"
PIPELINE_VIS_DIR="${OUTPUT_ROOT}/pipeline_vis"

mkdir -p "${REPORT_DIR}" "${OCR_WEIGHT_DIR}" "${PIPELINE_VIS_DIR}"

run() {
  echo
  echo "[RUN] $*"
  "$@"
}

train_ocr() {
  local name="$1"
  local label_root="$2"
  local weight_path="$3"
  shift 3
  if [[ "${OCR_WORLD_SIZE}" -gt 1 ]]; then
    echo "[OCR:${name}] device spec=${OCR_DEVICE_SPEC} world_size=${OCR_WORLD_SIZE} global_batch=${OCR_BATCH} per_proc_batch=${OCR_BATCH_PER_PROC}"
    run "${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node "${OCR_WORLD_SIZE}" \
      src/recognition/train_crnn.py \
      --train-label "${label_root}/train_labels.txt" \
      --val-label "${label_root}/val_labels.txt" \
      --epochs "${CRNN_EPOCHS}" \
      --batch-size "${OCR_BATCH_PER_PROC}" \
      --num-workers "${OCR_NUM_WORKERS}" \
      --device "${OCR_DEVICE}" \
      --img-width "${OCR_IMG_WIDTH}" \
      --img-height "${OCR_IMG_HEIGHT}" \
      --decode-method "${OCR_DECODE_METHOD}" \
      --beam-width "${OCR_BEAM_WIDTH}" \
      --plate-mode "${OCR_PLATE_MODE}" \
      --early-stop-start "${OCR_EARLY_STOP_START}" \
      --early-stop-patience "${OCR_EARLY_STOP_PATIENCE}" \
      --output "${weight_path}" \
      "$@"
  else
    echo "[OCR:${name}] device=${OCR_DEVICE} batch=${OCR_BATCH_PER_PROC}"
    run "${PYTHON_BIN}" src/recognition/train_crnn.py \
      --train-label "${label_root}/train_labels.txt" \
      --val-label "${label_root}/val_labels.txt" \
      --epochs "${CRNN_EPOCHS}" \
      --batch-size "${OCR_BATCH_PER_PROC}" \
      --num-workers "${OCR_NUM_WORKERS}" \
      --device "${OCR_DEVICE}" \
      --img-width "${OCR_IMG_WIDTH}" \
      --img-height "${OCR_IMG_HEIGHT}" \
      --decode-method "${OCR_DECODE_METHOD}" \
      --beam-width "${OCR_BEAM_WIDTH}" \
      --plate-mode "${OCR_PLATE_MODE}" \
      --early-stop-start "${OCR_EARLY_STOP_START}" \
      --early-stop-patience "${OCR_EARLY_STOP_PATIENCE}" \
      --output "${weight_path}" \
      "$@"
  fi
}

eval_ocr() {
  local name="$1"
  local label_file="$2"
  local weight_path="$3"
  shift 3
  run "${PYTHON_BIN}" src/analysis/evaluate_ocr.py \
    --weight "${weight_path}" \
    --label-file "${label_file}" \
    --name "${name}" \
    --predictions "${REPORT_DIR}/${name}_ocr_predictions.json" \
    --report "${REPORT_DIR}/${name}_ocr_report.md" \
    --summary-json "${REPORT_DIR}/${name}_ocr_summary.json" \
    --cases-csv "${REPORT_DIR}/${name}_ocr_cases.csv" \
    --device "${OCR_DEVICE}" \
    --img-width "${OCR_IMG_WIDTH}" \
    --img-height "${OCR_IMG_HEIGHT}" \
    --decode-method "${OCR_DECODE_METHOD}" \
    --beam-width "${OCR_BEAM_WIDTH}" \
    --plate-mode "${OCR_PLATE_MODE}" \
    "$@"
}

run_pipeline_exp() {
  local name="$1"
  local weight_path="$2"
  shift 2
  run "${PYTHON_BIN}" src/pipeline/infer_pipeline.py \
    --image-dir "${DATASET_DIR}/test" \
    --det-weight "${DET_WEIGHT}" \
    --rec-weight "${weight_path}" \
    --output-dir "${PIPELINE_VIS_DIR}/${name}" \
    --report "${REPORT_DIR}/${name}_pipeline_report.md" \
    --summary-json "${REPORT_DIR}/${name}_pipeline_summary.json" \
    --cases-csv "${REPORT_DIR}/${name}_pipeline_cases.csv" \
    --experiment-name "${name}" \
    --device "${PIPELINE_DEVICE}" \
    --crop-strategy "${PIPELINE_CROP_STRATEGY}" \
    --img-width "${OCR_IMG_WIDTH}" \
    --img-height "${OCR_IMG_HEIGHT}" \
    --decode-method "${OCR_DECODE_METHOD}" \
    --beam-width "${OCR_BEAM_WIDTH}" \
    --plate-mode "${OCR_PLATE_MODE}" \
    --ocr-tta "${PIPELINE_TTA}" \
    "$@"
}

echo "[1/12] Inspect dataset"
run "${PYTHON_BIN}" src/data/inspect_dataset.py \
  --dataset "${DATASET_DIR}" \
  --output "${REPORT_DIR}/dataset_report.md"

echo "[2/12] Build YOLO dataset"
run "${PYTHON_BIN}" src/data/build_yolo_dataset.py \
  --dataset "${DATASET_DIR}" \
  --output "${YOLO_DATA_DIR}"

echo "[3/12] Resolve detector weights"
if [[ -n "${DETECT_WEIGHT_OVERRIDE}" ]]; then
  DET_WEIGHT="${DETECT_WEIGHT_OVERRIDE}"
  echo "Using detector weights: ${DET_WEIGHT}"
else
  run "${PYTHON_BIN}" src/detection/train_yolo.py \
    --data "${YOLO_DATA_DIR}/data.yaml" \
    --model "${YOLO_MODEL}" \
    --epochs "${YOLO_EPOCHS}" \
    --batch "${DETECT_BATCH}" \
    --device "${DETECT_DEVICE}" \
    --workers "${DETECT_WORKERS}" \
    --cache "${DETECT_CACHE}" \
    --project "${DETECT_PROJECT}" \
    --name "plate" \
    $([[ "${DETECT_NO_AMP}" == "1" ]] && printf '%s' "--no-amp")
  DET_WEIGHT="${DETECT_PROJECT}/plate/weights/best.pt"
fi

echo "[4/12] Build OCR crops without perspective"
run "${PYTHON_BIN}" src/data/build_ocr_dataset.py \
  --dataset "${DATASET_DIR}" \
  --output "${OCR_BBOX_DIR}" \
  --width "${OCR_IMG_WIDTH}" \
  --height "${OCR_IMG_HEIGHT}"

echo "[5/12] Build OCR crops with perspective"
run "${PYTHON_BIN}" src/data/build_ocr_dataset.py \
  --dataset "${DATASET_DIR}" \
  --output "${OCR_PERSPECTIVE_DIR}" \
  --width "${OCR_IMG_WIDTH}" \
  --height "${OCR_IMG_HEIGHT}" \
  --perspective

echo "[6/12] Baseline OCR: bbox crop + no augment"
BASELINE_WEIGHT="${OCR_WEIGHT_DIR}/baseline_bbox_noaug.pth"
train_ocr "baseline_bbox_noaug" "${OCR_BBOX_DIR}" "${BASELINE_WEIGHT}" --no-augment
eval_ocr "baseline_bbox_noaug" "${OCR_BBOX_DIR}/test_labels.txt" "${BASELINE_WEIGHT}" --no-rule-correct

echo "[7/12] OCR augment experiment: bbox crop + augment"
AUGMENT_WEIGHT="${OCR_WEIGHT_DIR}/augment_bbox_aug.pth"
train_ocr "augment_bbox_aug" "${OCR_BBOX_DIR}" "${AUGMENT_WEIGHT}"
eval_ocr "augment_bbox_aug" "${OCR_BBOX_DIR}/test_labels.txt" "${AUGMENT_WEIGHT}" --no-rule-correct

echo "[8/12] OCR rectification experiment: perspective crop + no augment"
PERSPECTIVE_WEIGHT="${OCR_WEIGHT_DIR}/perspective_rect_noaug.pth"
train_ocr "perspective_rect_noaug" "${OCR_PERSPECTIVE_DIR}" "${PERSPECTIVE_WEIGHT}" --no-augment
eval_ocr "perspective_rect_noaug" "${OCR_PERSPECTIVE_DIR}/test_labels.txt" "${PERSPECTIVE_WEIGHT}" --no-rule-correct

echo "[9/12] Final OCR: perspective crop + augment"
FINAL_WEIGHT="${OCR_WEIGHT_DIR}/final_perspective_aug.pth"
train_ocr "final_perspective_aug" "${OCR_PERSPECTIVE_DIR}" "${FINAL_WEIGHT}"
eval_ocr "final_perspective_aug" "${OCR_PERSPECTIVE_DIR}/test_labels.txt" "${FINAL_WEIGHT}"

echo "[10/12] OCR comparison table"
run "${PYTHON_BIN}" src/analysis/compare_experiments.py \
  --item baseline_bbox_noaug="${REPORT_DIR}/baseline_bbox_noaug_ocr_summary.json" \
  --item augment_bbox_aug="${REPORT_DIR}/augment_bbox_aug_ocr_summary.json" \
  --item perspective_rect_noaug="${REPORT_DIR}/perspective_rect_noaug_ocr_summary.json" \
  --item final_perspective_aug="${REPORT_DIR}/final_perspective_aug_ocr_summary.json" \
  --output "${REPORT_DIR}/ocr_experiment_comparison.md"

echo "[11/12] End-to-end pipeline experiments"
run_pipeline_exp "final_pipeline_no_rule" "${FINAL_WEIGHT}" --no-rule-correct
run_pipeline_exp "final_pipeline_rule" "${FINAL_WEIGHT}"

echo "[12/12] Pipeline comparison table"
COMPARE_ARGS=(
  --item "final_pipeline_no_rule=${REPORT_DIR}/final_pipeline_no_rule_pipeline_summary.json"
  --item "final_pipeline_rule=${REPORT_DIR}/final_pipeline_rule_pipeline_summary.json"
)
if [[ "${RUN_CONF_SWEEP}" == "1" ]]; then
  for conf in ${CONF_VALUES}; do
    conf_tag="${conf/./}"
    name="final_pipeline_conf_${conf_tag}"
    run_pipeline_exp "${name}" "${FINAL_WEIGHT}" --conf "${conf}" --no-rule-correct
    COMPARE_ARGS+=(--item "${name}=${REPORT_DIR}/${name}_pipeline_summary.json")
  done
fi
run "${PYTHON_BIN}" src/analysis/compare_experiments.py \
  "${COMPARE_ARGS[@]}" \
  --output "${REPORT_DIR}/pipeline_experiment_comparison.md"

echo
echo "Done."
echo "Detector weight: ${DET_WEIGHT}"
echo "Final OCR weight: ${FINAL_WEIGHT}"
echo "Reports: ${REPORT_DIR}"
