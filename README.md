# Chinese License Plate Recognition

中国车牌识别工程，覆盖检测、裁剪、几何规整、OCR 识别、规则纠错和端到端评估的完整流程。

项目当前面向 CCPD 风格数据组织与文件名标注，适合课程项目、实验复现和后续工程扩展。仓库默认不捆绑数据集，但已经附带一套最终“可直接推理”的发布权重，clone 后即可跑命令行推理和前端演示。

## Features

- 基于 YOLOv8 的车牌检测训练与推理流程
- 基于 CRNN + CTC 的车牌字符识别 baseline
- 支持 CTC beam search 和 `green8` 新能源绿牌约束解码
- 支持 bbox 裁剪和透视矫正两种车牌规整路径
- 面向中国车牌格式的后处理纠错规则
- 端到端推理脚本，输出可视化、错误样例和指标报告
- 附带可直接推理的最终检测 / OCR 权重
- 针对 CCPD 风格文件名提供标签解析与数据构建工具
- 支持 detector crop + perspective crop 混合训练，以及 hard example replay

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
  analysis/       experiment evaluation and comparison tools
  data/           dataset inspection and conversion
  detection/      YOLO training, inference, cropping
  postprocess/    rule-based correction for Chinese plates
  recognition/    CRNN OCR models, datasets, metrics
  rectification/  resize padding and perspective utilities
  pipeline/       end-to-end inference pipeline
  utils/          IO, logging, random seed helpers
run_all.sh
run_experiments.sh
run_experiments_remote.sh
requirements.txt
weights/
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

### 3. Direct inference with bundled weights

仓库已经附带两份最终推理权重：

```text
weights/plate_detector_yolov8n.pt
weights/plate_ocr_green8_crnn.pth
```

如果你现在只想演示推理，不需要准备训练数据，直接跳到“Inference”或“Web demo”即可。

### 4. Prepare the dataset

本仓库默认使用如下目录结构：

```text
dataset/
  train/
  val/
  test/
```

推荐使用 [CCPD](https://github.com/detectRecog/CCPD) 或兼容其文件名编码规则的数据。仓库默认不提交 `dataset/` 和 `outputs/`，以保持仓库轻量。

### 5. Inspect the dataset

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
  --img-width 224 \
  --decode-method beam \
  --beam-width 10 \
  --plate-mode green8 \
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
  --weight weights/plate_detector_yolov8n.pt \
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
  --weight weights/plate_ocr_green8_crnn.pth \
  --image-dir outputs/crops/test_detected \
  --img-width 224 \
  --decode-method beam \
  --beam-width 10 \
  --plate-mode green8 \
  --output outputs/ocr_predictions.json \
  --device cpu
```

### End-to-end pipeline

```bash
python src/pipeline/infer_pipeline.py \
  --image-dir dataset/test \
  --det-weight weights/plate_detector_yolov8n.pt \
  --rec-weight weights/plate_ocr_green8_crnn.pth \
  --output-dir outputs/vis \
  --img-width 224 \
  --decode-method beam \
  --beam-width 10 \
  --plate-mode green8 \
  --ocr-tta tight,left_pad,right_pad,vertical_pad \
  --device cpu
```

### Web demo

仓库现在提供了一个可直接演示“上传图片 -> 返回识别结果”的前端：

```bash
python src/web/app.py \
  --host 127.0.0.1 \
  --port 8000 \
  --device cpu
```

然后打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。

页面特性：

- 支持多图上传和批量推理
- 展示原图、检测可视化、识别结果和 beam 候选
- 当上传文件名保留 CCPD 标注信息时，会自动显示本次上传的准确率摘要
- 同时提供 `GET /api/health` 和 `POST /api/infer`，后续可继续封成接口服务

前端默认读取：

```text
weights/plate_detector_yolov8n.pt
weights/plate_ocr_green8_crnn.pth
```

如果你想切到自己训练出来的其他权重，可以显式传：

```bash
python src/web/app.py \
  --det-weight /path/to/your_detector.pt \
  --rec-weight /path/to/your_ocr.pth \
  --device 0
```

主要输出包括：

- `outputs/vis`：检测框、车牌文本和置信度可视化
- `outputs/crops/pipeline`：端到端生成的车牌裁剪图
- `outputs/errors`：可自动对齐真值时的错误样例
- `outputs/reports/experiment_report.md`：课程报告可直接引用的实验分析
- `outputs/reports/experiment_summary.json`：结构化实验汇总
- `outputs/reports/case_details.csv`：逐样本明细，便于表格和误差分析

Web demo 运行时会额外产生：

- `outputs/web/<request_id>/inputs`：本次上传的原图
- `outputs/web/<request_id>/visualizations`：带检测框和识别结果的可视化图
- `outputs/web/<request_id>/reports`：本次上传自动生成的 summary / report / cases

## Rule-based Postprocessing

`src/postprocess/plate_rule.py` 内置针对中国普通车牌和新能源车牌的格式约束，并对以下常见 OCR 混淆进行位置相关修正：

```text
O/0, I/1, B/8, S/5, Z/2
```

这一步主要用于提升整牌准确率，而不是替代识别模型本身。

当 `beam + green8` 已经解出合法 8 位新能源牌时，推理会直接采用该结果，不再强行做二次字符串修正。

## Experiment Analysis

端到端推理现在支持直接生成实验材料，也支持关闭规则纠错做消融对比。

### Run one experiment

```bash
python src/pipeline/infer_pipeline.py \
  --image-dir dataset/test \
  --det-weight outputs/detect_train/plate/weights/best.pt \
  --rec-weight outputs/best_crnn.pth \
  --output-dir outputs/vis/final \
  --report outputs/reports/final_report.md \
  --summary-json outputs/reports/final_summary.json \
  --cases-csv outputs/reports/final_cases.csv \
  --experiment-name final \
  --img-width 224 \
  --decode-method beam \
  --beam-width 10 \
  --plate-mode green8 \
  --ocr-tta tight,left_pad,right_pad,vertical_pad \
  --device cpu
```

### Disable rule correction for ablation

```bash
python src/pipeline/infer_pipeline.py \
  --image-dir dataset/test \
  --det-weight outputs/detect_train/plate/weights/best.pt \
  --rec-weight outputs/best_crnn.pth \
  --output-dir outputs/vis/no_rule \
  --report outputs/reports/no_rule_report.md \
  --summary-json outputs/reports/no_rule_summary.json \
  --cases-csv outputs/reports/no_rule_cases.csv \
  --experiment-name no_rule \
  --no-rule-correct \
  --img-width 224 \
  --decode-method beam \
  --beam-width 10 \
  --plate-mode green8 \
  --ocr-tta tight,left_pad,right_pad,vertical_pad \
  --device cpu
```

### Compare multiple experiments

```bash
python src/analysis/compare_experiments.py \
  --item baseline=outputs/reports/baseline_summary.json \
  --item perspective=outputs/reports/perspective_summary.json \
  --item final=outputs/reports/final_summary.json \
  --output outputs/reports/experiment_comparison.md
```

如需只对已有 `pipeline_predictions.json` 重新出报告，可直接运行：

```bash
python src/analysis/evaluate_pipeline.py \
  --predictions outputs/vis/final/pipeline_predictions.json \
  --name final \
  --report outputs/reports/final_report.md \
  --summary-json outputs/reports/final_summary.json \
  --cases-csv outputs/reports/final_cases.csv
```

### Build the tuning report

今天下午的调优过程已经可以直接从实验 summary JSON 生成 Markdown 和 Word 报告：

```bash
python src/analysis/build_tuning_report.py
```

默认输出：

- `docs/2026-05-27-下午调优实验报告.md`
- `docs/2026-05-27-下午调优实验报告.docx`

如果实验结果在远端服务器上，可先把对应的 `summary.json` 和权重拉到本地，再运行这个脚本统一整理报告。

## Green-Plate Accuracy Push

面向 `ccpd_green` 的推荐实验入口现在是：

```bash
OCR_DEVICE=0,1,2,3 \
OCR_BATCH=512 \
OCR_NUM_WORKERS=16 \
bash run_mixed_ocr_experiment.sh
```

这条脚本会自动完成：

- `224x48` 透视裁剪和 detector-box 裁剪数据构建
- `detected + perspective` base mixed OCR 训练
- 基于当前 best checkpoint 的 hard example 挖掘
- `hard replay` 最终 OCR 重训
- beam + `green8` 约束下的 OCR 和端到端评估
- 实验对比表以及错误长度 / 字符混淆对比表输出

## Detector-Box OCR Retraining

如果端到端效果明显低于 OCR 单独评估，通常是因为 OCR 训练时使用真值裁剪，而推理时使用检测框裁剪，存在域偏移。仓库现在提供一条专门的“检测框 OCR”实验链路：

```bash
bash run_detected_ocr_experiment.sh
```

这条脚本会完成：

- 用检测器在 `train/val/test` 上生成 OCR 裁剪数据
- 用检测框裁剪重新训练一版 CRNN
- 评估检测框 OCR 的纯识别效果
- 跑新的端到端结果，并与原始 pipeline 结果对比

如需单独构建检测框 OCR 数据集，可直接运行：

```bash
python src/data/build_detected_ocr_dataset.py \
  --dataset dataset \
  --det-weight outputs/detect_train/plate/weights/best.pt \
  --output outputs/experiments/ocr_detected \
  --report outputs/reports/detected_ocr_dataset_report.md \
  --summary-json outputs/reports/detected_ocr_dataset_summary.json \
  --device cpu
```

## Mixed OCR Training

如果检测框 OCR 已经明显提升端到端效果，但还想继续压缩“检测框训练分布”和“真值字符分布”之间的差距，可以继续做混合训练：

```bash
bash run_mixed_ocr_experiment.sh
```

这条脚本会：

- 复用或重建检测框 OCR 数据集
- 将“检测框裁剪”与“真值透视裁剪”混合训练一版 CRNN
- 在检测框测试集上评估新的 OCR
- 输出新的端到端对比结果

如需直接拉高 batch，可通过环境变量控制，例如：

```bash
OCR_BATCH=512 OCR_NUM_WORKERS=16 bash run_mixed_ocr_experiment.sh
```

### Run the full report-oriented experiment suite

```bash
chmod +x run_experiments.sh
DATASET_DIR=dataset DEVICE=0 YOLO_EPOCHS=50 CRNN_EPOCHS=50 ./run_experiments.sh
```

该脚本会自动产出两类对比结果：

- `outputs/experiments/reports/ocr_experiment_comparison.md`
- `outputs/experiments/reports/pipeline_experiment_comparison.md`

其中 OCR 对比覆盖：

- `baseline_bbox_noaug`
- `augment_bbox_aug`
- `perspective_rect_noaug`
- `final_perspective_aug`

端到端对比覆盖：

- `final_pipeline_no_rule`
- `final_pipeline_rule`
- 可选检测阈值 sweep

### Run on a remote server

```bash
chmod +x run_experiments_remote.sh
REMOTE_HOST=172.31.22.13 \
REMOTE_USER=root \
REMOTE_PASS='your_password' \
REMOTE_WORKDIR=/data/yanmaolin/license-plate-recognition \
REMOTE_DATASET_DIR=/data/yanmaolin/license-plate-recognition/dataset \
REMOTE_DEVICE=0 \
./run_experiments_remote.sh
```

远端脚本会：

- 打包并同步当前仓库代码到服务器
- 可选创建远端虚拟环境并安装依赖
- 在服务器上执行 `run_experiments.sh`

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
