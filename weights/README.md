# Inference Weights

本目录保存仓库当前默认发布的“可直接推理”版本权重。

- `plate_detector_yolov8n.pt`：YOLOv8n 车牌检测权重
- `plate_ocr_green8_crnn.pth`：CRNN OCR 权重，使用 `beam + green8` 解码配置训练

推荐搭配以下入口直接使用：

- 命令行端到端推理：`python src/pipeline/infer_pipeline.py ...`
- Web 前端演示：`python src/web/app.py`

这些权重用于课程实验演示和仓库复现，不包含训练数据。
