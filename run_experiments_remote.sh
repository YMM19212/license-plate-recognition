#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_HOST:?Set REMOTE_HOST}"
: "${REMOTE_USER:?Set REMOTE_USER}"
: "${REMOTE_PASS:?Set REMOTE_PASS}"

REMOTE_WORKDIR="${REMOTE_WORKDIR:-/data/yanmaolin/license-plate-recognition}"
REMOTE_DATASET_DIR="${REMOTE_DATASET_DIR:-${REMOTE_WORKDIR}/dataset}"
REMOTE_PYTHON_BIN="${REMOTE_PYTHON_BIN:-python3}"
REMOTE_DEVICE="${REMOTE_DEVICE:-0}"
REMOTE_BOOTSTRAP="${REMOTE_BOOTSTRAP:-1}"
REMOTE_VENV_DIR="${REMOTE_VENV_DIR:-${REMOTE_WORKDIR}/.venv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/experiments}"
YOLO_DATA_DIR="${YOLO_DATA_DIR:-}"
DETECT_DEVICE="${DETECT_DEVICE:-${REMOTE_DEVICE}}"
OCR_DEVICE="${OCR_DEVICE:-0}"
DETECT_BATCH="${DETECT_BATCH:-64}"
OCR_BATCH="${OCR_BATCH:-32}"
DETECT_WORKERS="${DETECT_WORKERS:-32}"
DETECT_CACHE="${DETECT_CACHE:-ram}"
DETECT_NO_AMP="${DETECT_NO_AMP:-1}"
YOLO_EPOCHS="${YOLO_EPOCHS:-50}"
CRNN_EPOCHS="${CRNN_EPOCHS:-50}"
BATCH="${BATCH:-16}"
YOLO_MODEL="${YOLO_MODEL:-yolov8n.pt}"
RUN_CONF_SWEEP="${RUN_CONF_SWEEP:-1}"
CONF_VALUES="${CONF_VALUES:-0.25 0.40 0.60}"
DETECT_WEIGHT_OVERRIDE="${DETECT_WEIGHT_OVERRIDE:-}"

ARCHIVE_PATH="$(mktemp /tmp/license-plate-recognition.XXXXXX.tar.gz)"
REMOTE_EXEC_PATH="$(mktemp /tmp/license-plate-remote.XXXXXX.sh)"
trap 'rm -f "${ARCHIVE_PATH}" "${REMOTE_EXEC_PATH}"' EXIT

tar \
  --exclude=".git" \
  --exclude=".venv" \
  --exclude="__pycache__" \
  --exclude="outputs" \
  --exclude="dataset" \
  -czf "${ARCHIVE_PATH}" .

export REMOTE_HOST REMOTE_USER REMOTE_PASS REMOTE_WORKDIR REMOTE_DATASET_DIR REMOTE_PYTHON_BIN
export REMOTE_DEVICE REMOTE_BOOTSTRAP REMOTE_VENV_DIR OUTPUT_ROOT YOLO_EPOCHS CRNN_EPOCHS BATCH
export YOLO_MODEL RUN_CONF_SWEEP CONF_VALUES DETECT_WEIGHT_OVERRIDE REMOTE_EXEC_PATH YOLO_DATA_DIR ARCHIVE_PATH
export DETECT_DEVICE OCR_DEVICE DETECT_BATCH OCR_BATCH DETECT_WORKERS DETECT_CACHE DETECT_NO_AMP

cat > "${REMOTE_EXEC_PATH}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

cd "${REMOTE_WORKDIR}"
tar -xzf repo.tar.gz
rm -f repo.tar.gz

if [[ "${REMOTE_BOOTSTRAP}" == "1" ]]; then
  if [[ ! -d "${REMOTE_VENV_DIR}" ]]; then
    "${REMOTE_PYTHON_BIN}" -m venv "${REMOTE_VENV_DIR}"
  fi
  . "${REMOTE_VENV_DIR}/bin/activate"
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  REMOTE_RUN_PYTHON="${REMOTE_VENV_DIR}/bin/python"
else
  if [[ -d "${REMOTE_VENV_DIR}" ]]; then
    . "${REMOTE_VENV_DIR}/bin/activate"
    REMOTE_RUN_PYTHON="${REMOTE_VENV_DIR}/bin/python"
  else
    REMOTE_RUN_PYTHON="${REMOTE_PYTHON_BIN}"
  fi
fi

chmod +x run_experiments.sh
DATASET_DIR="${REMOTE_DATASET_DIR}" \
OUTPUT_ROOT="${OUTPUT_ROOT}" \
YOLO_DATA_DIR="${YOLO_DATA_DIR}" \
PYTHON_BIN="${REMOTE_RUN_PYTHON}" \
DEVICE="${REMOTE_DEVICE}" \
DETECT_DEVICE="${DETECT_DEVICE}" \
OCR_DEVICE="${OCR_DEVICE}" \
DETECT_BATCH="${DETECT_BATCH}" \
OCR_BATCH="${OCR_BATCH}" \
DETECT_WORKERS="${DETECT_WORKERS}" \
DETECT_CACHE="${DETECT_CACHE}" \
DETECT_NO_AMP="${DETECT_NO_AMP}" \
YOLO_EPOCHS="${YOLO_EPOCHS}" \
CRNN_EPOCHS="${CRNN_EPOCHS}" \
BATCH="${BATCH}" \
YOLO_MODEL="${YOLO_MODEL}" \
RUN_CONF_SWEEP="${RUN_CONF_SWEEP}" \
CONF_VALUES="${CONF_VALUES}" \
DETECT_WEIGHT_OVERRIDE="${DETECT_WEIGHT_OVERRIDE}" \
./run_experiments.sh
EOF

expect <<'EOF'
set timeout -1
log_user 1
spawn ssh -o StrictHostKeyChecking=no $env(REMOTE_USER)@$env(REMOTE_HOST) "mkdir -p $env(REMOTE_WORKDIR)"
expect "*password:*" { send -- "$env(REMOTE_PASS)\r" }
expect eof
EOF

expect <<'EOF'
set timeout -1
log_user 1
spawn scp -o StrictHostKeyChecking=no $env(ARCHIVE_PATH) $env(REMOTE_USER)@$env(REMOTE_HOST):$env(REMOTE_WORKDIR)/repo.tar.gz
expect "*password:*" { send -- "$env(REMOTE_PASS)\r" }
expect eof
EOF

expect <<'EOF'
set timeout -1
log_user 1
spawn scp -o StrictHostKeyChecking=no $env(REMOTE_EXEC_PATH) $env(REMOTE_USER)@$env(REMOTE_HOST):$env(REMOTE_WORKDIR)/remote_exec.sh
expect "*password:*" { send -- "$env(REMOTE_PASS)\r" }
expect eof
EOF

expect <<'EOF'
set timeout -1
log_user 1
spawn ssh -o StrictHostKeyChecking=no $env(REMOTE_USER)@$env(REMOTE_HOST) "export REMOTE_WORKDIR='$env(REMOTE_WORKDIR)' REMOTE_DATASET_DIR='$env(REMOTE_DATASET_DIR)' REMOTE_PYTHON_BIN='$env(REMOTE_PYTHON_BIN)' REMOTE_DEVICE='$env(REMOTE_DEVICE)' REMOTE_BOOTSTRAP='$env(REMOTE_BOOTSTRAP)' REMOTE_VENV_DIR='$env(REMOTE_VENV_DIR)' OUTPUT_ROOT='$env(OUTPUT_ROOT)' YOLO_DATA_DIR='$env(YOLO_DATA_DIR)' DETECT_DEVICE='$env(DETECT_DEVICE)' OCR_DEVICE='$env(OCR_DEVICE)' DETECT_BATCH='$env(DETECT_BATCH)' OCR_BATCH='$env(OCR_BATCH)' DETECT_WORKERS='$env(DETECT_WORKERS)' DETECT_CACHE='$env(DETECT_CACHE)' DETECT_NO_AMP='$env(DETECT_NO_AMP)' YOLO_EPOCHS='$env(YOLO_EPOCHS)' CRNN_EPOCHS='$env(CRNN_EPOCHS)' BATCH='$env(BATCH)' YOLO_MODEL='$env(YOLO_MODEL)' RUN_CONF_SWEEP='$env(RUN_CONF_SWEEP)' CONF_VALUES='$env(CONF_VALUES)' DETECT_WEIGHT_OVERRIDE='$env(DETECT_WEIGHT_OVERRIDE)'; bash '$env(REMOTE_WORKDIR)'/remote_exec.sh"
expect "*password:*" { send -- "$env(REMOTE_PASS)\r" }
expect eof
EOF
