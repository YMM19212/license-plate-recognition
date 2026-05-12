# Chinese License Plate Recognition

中国车牌识别工程，覆盖检测、裁剪、几何规整、OCR 识别、规则纠错和端到端评估的完整流程。

项目当前面向 CCPD 风格数据组织与文件名标注，适合课程项目、实验复现和后续工程扩展。仓库聚焦可训练、可推理、可评估的基础能力，不捆绑数据集和训练权重。

## Features

- 基于 YOLOv8 的车牌检测训练与推理流程
- 基于 CRNN + CTC 的车牌字符识别 baseline
- 支持 bbox 裁剪和透视矫正两种车牌规整路径
- 面向中国车牌格式的后处理纠错规则
- 端到端推理脚本，输出可视化、错误样例和指标报告
- 针对 CCPD 风格文件名提供标签解析与数据构建工具

## Pipeline

```text
Input Image
  -> Plate Detection
  -> Plate Crop / Rectification
  -> OCR Recognition
  -> Plate Rule Correction
  -> Visualization and Metrics
```

## Repository Layout

```text
configs/
src/
  data/           dataset inspection and conversion
  detection/      YOLO training, inference, cropping
  postprocess/    rule-based correction for Chinese plates
  recognition/    CRNN OCR models, datasets, metrics
  rectification/  resize padding and perspective utilities
  pipeline/       end-to-end inference pipeline
  utils/          IO, logging, random seed helpers
run_all.sh
requirements.txt
```

## Quick Start

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/YMM19212/license-plate-recognition.git
cd license-plate-recognition
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

本仓库默认使用如下目录结构：

```text
dataset/
  train/
  val/
  test/
```

推荐使用 [CCPD](https://github.com/detectRecog/CCPD) 或兼容其文件名编码规则的数据。仓库默认不提交 `dataset/` 和 `outputs/`，以保持仓库轻量。

### 4. Inspect the dataset

```bash
python src/data/inspect_dataset.py --dataset dataset --output dataset_report.md
```

该脚本会检查：

- 图像文件是否可读取
- CCPD 风格文件名是否可解析
- bbox / 四角点信息是否完整
- 是否适合后续转换为 YOLO / OCR 数据

## Data Preparation

### Build YOLO detection dataset

```bash
python src/data/build_yolo_dataset.py --dataset dataset --output dataset/yolo
```

### Build OCR crop dataset

```bash
python src/data/build_ocr_dataset.py --dataset dataset --output outputs/crops --perspective
```

如果源数据没有四角点，可去掉 `--perspective`，系统会回退到 bbox crop + resize/padding。

## Training

### Train the detector

```bash
python src/detection/train_yolo.py \
  --data dataset/yolo/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --device cpu
```

默认最佳权重输出到：

```text
outputs/detect_train/plate/weights/best.pt
```

### Train the OCR model

```bash
python src/recognition/train_crnn.py \
  --train-label outputs/crops/train_labels.txt \
  --val-label outputs/crops/val_labels.txt \
  --epochs 100 \
  --batch-size 64 \
  --lr 0.001 \
  --device cpu
```

默认最佳权重输出到：

```text
outputs/best_crnn.pth
```

## Inference

### Detection inference

```bash
python src/detection/infer_yolo.py \
  --weight outputs/detect_train/plate/weights/best.pt \
  --image-dir dataset/test \
  --output outputs/detections.json \
  --save-vis \
  --device cpu
```

### Crop detected plates

```bash
python src/detection/crop_plate.py \
  --image-dir dataset/test \
  --detections outputs/detections.json \
  --output-dir outputs/crops/test_detected \
  --label-file outputs/crops/test_detected_labels.txt \
  --ccpd-fallback
```

### OCR inference

```bash
python src/recognition/infer_crnn.py \
  --weight outputs/best_crnn.pth \
  --image-dir outputs/crops/test_detected \
  --output outputs/ocr_predictions.json \
  --device cpu
```

### End-to-end pipeline

```bash
python src/pipeline/infer_pipeline.py \
  --image-dir dataset/test \
  --det-weight outputs/detect_train/plate/weights/best.pt \
  --rec-weight outputs/best_crnn.pth \
  --output-dir outputs/vis \
  --device cpu
```

主要输出包括：

- `outputs/vis`：检测框、车牌文本和置信度可视化
- `outputs/crops/pipeline`：端到端生成的车牌裁剪图
- `outputs/errors`：可自动对齐真值时的错误样例
- `outputs/reports/experiment_report.md`：字符准确率、整牌准确率、CER、平均编辑距离

## Rule-based Postprocessing

`src/postprocess/plate_rule.py` 内置针对中国普通车牌和新能源车牌的格式约束，并对以下常见 OCR 混淆进行位置相关修正：

```text
O/0, I/1, B/8, S/5, Z/2
```

这一步主要用于提升整牌准确率，而不是替代识别模型本身。

## One-command Workflow

```bash
chmod +x run_all.sh
./run_all.sh
```

可以通过环境变量覆盖默认训练参数：

```bash
YOLO_EPOCHS=10 CRNN_EPOCHS=10 BATCH=8 DEVICE=cpu ./run_all.sh
```

## Notes

- 默认命令使用 `cpu`，如使用 GPU 可将 `--device cpu` 改为 `0` 或 `cuda`
- 本仓库未附带训练数据、预训练权重和生成结果
- 当前 OCR 基线为 CRNN，`src/recognition/transformer_ocr.py` 预留了更强模型的扩展接口

## Roadmap

- 使用更完整的 CCPD 子集做多场景泛化实验
- 将检测升级为关键点预测，减少透视矫正误差
- 引入 SVTR、PARSeq 或轻量 Transformer OCR
- 增加 ONNX / TensorRT 导出与部署脚本
- 补充更细粒度的错误分析与类别统计

## License

This project is released under the [MIT License](./LICENSE).
