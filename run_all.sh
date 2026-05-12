#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
YOLO_MODEL="${YOLO_MODEL:-yolov8n.pt}"
YOLO_EPOCHS="${YOLO_EPOCHS:-50}"
CRNN_EPOCHS="${CRNN_EPOCHS:-50}"
BATCH="${BATCH:-16}"
DEVICE="${DEVICE:-cpu}"

echo "[1/7] Inspect dataset"
"${PYTHON_BIN}" src/data/inspect_dataset.py --dataset dataset --output dataset_report.md

echo "[2/7] Build YOLO dataset"
"${PYTHON_BIN}" src/data/build_yolo_dataset.py --dataset dataset --output dataset/yolo

echo "[3/7] Train YOLO detector"
"${PYTHON_BIN}" src/detection/train_yolo.py \
  --data dataset/yolo/data.yaml \
  --model "${YOLO_MODEL}" \
  --epochs "${YOLO_EPOCHS}" \
  --batch "${BATCH}" \
  --device "${DEVICE}"

DET_WEIGHT="outputs/detect_train/plate/weights/best.pt"

echo "[4/7] YOLO inference"
"${PYTHON_BIN}" src/detection/infer_yolo.py \
  --weight "${DET_WEIGHT}" \
  --image-dir dataset/test \
  --output outputs/detections.json \
  --save-vis \
  --device "${DEVICE}"

echo "[5/7] Crop plates and build OCR labels"
"${PYTHON_BIN}" src/detection/crop_plate.py \
  --image-dir dataset/test \
  --detections outputs/detections.json \
  --output-dir outputs/crops/test_detected \
  --label-file outputs/crops/test_detected_labels.txt \
  --ccpd-fallback
"${PYTHON_BIN}" src/data/build_ocr_dataset.py --dataset dataset --output outputs/crops --perspective

echo "[6/7] Train CRNN OCR"
"${PYTHON_BIN}" src/recognition/train_crnn.py \
  --train-label outputs/crops/train_labels.txt \
  --val-label outputs/crops/val_labels.txt \
  --epochs "${CRNN_EPOCHS}" \
  --batch-size "${BATCH}" \
  --device "${DEVICE}"

REC_WEIGHT="outputs/best_crnn.pth"

echo "[7/7] End-to-end inference"
"${PYTHON_BIN}" src/pipeline/infer_pipeline.py \
  --image-dir dataset/test \
  --det-weight "${DET_WEIGHT}" \
  --rec-weight "${REC_WEIGHT}" \
  --output-dir outputs/vis \
  --device "${DEVICE}"

echo "Done. See outputs/vis and outputs/reports/experiment_report.md"

