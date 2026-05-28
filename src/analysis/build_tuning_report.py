"""Build a markdown + docx report for the May 27 tuning session."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def f4(value: float) -> str:
    return f"{value:.4f}"


def metric_value(summary: dict[str, Any], key: str) -> float:
    return float(((summary.get("metrics") or {}).get("final") or {}).get(key, 0.0))


def detection_recall(summary: dict[str, Any]) -> float:
    return float(((summary.get("rates") or {}).get("detection_recall", 0.0)))


def count_value(summary: dict[str, Any], key: str) -> int:
    return int(((summary.get("counts") or {}).get(key, 0)))


def length_mismatch_count(summary: dict[str, Any], target_len: int, pred_len: int) -> int:
    for item in summary.get("length_mismatches") or []:
        if int(item.get("target_length", -1)) == target_len and int(item.get("pred_length", -1)) == pred_len:
            return int(item.get("count", 0))
    return 0


def char_confusion_count(summary: dict[str, Any], target: str, prediction: str) -> int:
    for item in summary.get("char_confusions") or []:
        if item.get("target") == target and item.get("prediction") == prediction:
            return int(item.get("count", 0))
    return 0


def top_char_confusions(summary: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
    return list((summary.get("char_confusions") or [])[:limit])


def build_markdown(data: dict[str, Any]) -> str:
    rows = data["rows"]
    hard = data["hard"]
    final_summary = data["final_summary"]
    prev_summary = data["previous_summary"]
    mixed_ocr = data["mixed_ocr"]
    final_ocr = data["final_ocr"]

    lines = [
        "# 2026年5月27日下午车牌识别调优报告",
        "",
        "## 1. 目标与结论",
        "",
        "本次下午调优的目标是，在不增加新数据、不重训检测器的前提下，把新能源绿牌端到端整牌准确率从可用原型继续往上推，并把主要误差从“掉位”转成更容易解释和处理的字符混淆。",
        "",
        f"最终版本 `detected_mixed_green8_hard_rule` 的端到端整牌准确率达到 **{pct(metric_value(final_summary, 'plate_accuracy'))}**，相比下午起始版本 `final_pipeline_rule` 的 **{pct(metric_value(data['initial_summary'], 'plate_accuracy'))}** 提升了 **{(metric_value(final_summary, 'plate_accuracy') - metric_value(data['initial_summary'], 'plate_accuracy')) * 100:.2f} 个百分点**。检测召回保持在 **{pct(detection_recall(final_summary))}**，说明本轮收益主要来自 OCR 端和解码策略，而不是检测器变化。",
        "",
        "## 2. 初始问题判断",
        "",
        "下午起始版本已经具备完整的检测-裁剪-OCR-规则纠错链路，但测试集误差有两个很明显的特征：",
        "",
        "- 训练时使用真值裁剪，推理时使用检测框裁剪，OCR 存在明显域偏移。",
        "- 新能源绿牌是 8 位序列，原始 greedy 解码对长序列稳定性不够，常见现象是 8 位掉成 7 位甚至 6 位。",
        "",
        "因此本轮调优不再继续追检测器，而是围绕检测框分布、OCR 训练分布和解码约束做针对性优化。",
        "",
        "## 3. 调优过程",
        "",
        "### 3.1 路线一：用检测框裁剪重建 OCR 训练集",
        "",
        "第一步把 OCR 训练输入从“真值裁剪”换成“检测框裁剪”，直接消除训练/推理分布不一致的问题。检测器保持冻结，只重建 OCR 数据并重训 CRNN。",
        "",
        f"这一步把端到端整牌准确率从 **{pct(metric_value(data['initial_summary'], 'plate_accuracy'))}** 提升到 **{pct(metric_value(data['detected_bbox_summary'], 'plate_accuracy'))}**，单次提升 **{(metric_value(data['detected_bbox_summary'], 'plate_accuracy') - metric_value(data['initial_summary'], 'plate_accuracy')) * 100:.2f} 个百分点**。这说明下午最关键的问题不是检测本身，而是 OCR 域偏移。",
        "",
        "### 3.2 路线二：检测框裁剪 + 真值透视裁剪混合训练",
        "",
        "第二步保留检测框裁剪训练样本，同时混入真值透视裁剪样本，并增强 OCR 训练中的 bbox jitter、模糊、压缩和轻度透视扰动，让模型既能贴近推理分布，又不失去干净字符形状学习。",
        "",
        f"这一步把端到端整牌准确率进一步从 **{pct(metric_value(data['detected_bbox_summary'], 'plate_accuracy'))}** 提升到 **{pct(metric_value(prev_summary, 'plate_accuracy'))}**。对应的 OCR 单模块整牌准确率达到 **{pct(metric_value(mixed_ocr, 'plate_accuracy'))}**，说明混合训练确实把检测框裁剪下的识别上限抬高了。",
        "",
        "### 3.3 路线三：224 宽输入 + beam 解码 + green8 约束 + hard replay",
        "",
        "第三步不再只是继续堆增强，而是针对新能源绿牌 8 位序列做定向优化：",
        "",
        "- OCR 输入从 160x48 提高到 224x48，缓解长序列被压缩后掉位的问题。",
        "- greedy 解码切到 beam search，并加入 `green8` 长度和位置约束。",
        "- 使用当前 mixed OCR 在训练集检测框裁剪上挖 hard cases，并额外重复回放。",
        "",
        f"hard example mining 一共挖出了 **{hard['hard_rows']}** 张难样本，占训练检测框裁剪集的 **{hard['hard_ratio'] * 100:.2f}%**。最终 OCR 单模块整牌准确率从 **{pct(metric_value(mixed_ocr, 'plate_accuracy'))}** 提升到 **{pct(metric_value(final_ocr, 'plate_accuracy'))}**，端到端整牌准确率则达到 **{pct(metric_value(final_summary, 'plate_accuracy'))}**。",
        "",
        "## 4. 关键结果对比",
        "",
        "| 阶段 | 关键改动 | 检测召回 | 整牌准确率 | 字符准确率 | CER | 相对上一版提升 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    previous_plate = None
    for row in rows:
        plate = metric_value(row["summary"], "plate_accuracy")
        delta = "-" if previous_plate is None else f"{(plate - previous_plate) * 100:.2f} pt"
        lines.append(
            f"| {row['name']} | {row['change']} | {pct(detection_recall(row['summary']))} | {pct(plate)} | {pct(metric_value(row['summary'], 'char_accuracy'))} | {f4(metric_value(row['summary'], 'cer'))} | {delta} |"
        )
        previous_plate = plate

    lines.extend(
        [
            "",
            "| OCR 单模块阶段 | 整牌准确率 | 字符准确率 | CER |",
            "| --- | ---: | ---: | ---: |",
            f"| Mixed OCR | {pct(metric_value(mixed_ocr, 'plate_accuracy'))} | {pct(metric_value(mixed_ocr, 'char_accuracy'))} | {f4(metric_value(mixed_ocr, 'cer'))} |",
            f"| Mixed + Hard + Green8 OCR | {pct(metric_value(final_ocr, 'plate_accuracy'))} | {pct(metric_value(final_ocr, 'char_accuracy'))} | {f4(metric_value(final_ocr, 'cer'))} |",
            "",
            "## 5. 误差模式变化",
            "",
            f"- `8位 -> 7位` 掉位错误从 **{data['len_8_to_7_before']}** 次下降到 **{data['len_8_to_7_after']}** 次，说明 224 宽输入和 beam + green8 对长序列稳定性帮助很大。",
            f"- `8位 -> 6位` 错误从 **{data['len_8_to_6_before']}** 次下降到 **{data['len_8_to_6_after']}** 次，长序列截断问题明显缓解。",
            f"- `1 -> 0` 混淆从 **{data['char_1_to_0_before']}** 次下降到 **{data['char_1_to_0_after']}** 次，说明 hard replay 对数字位的修正有正向作用。",
            f"- `C -> 0` 仍然顽固，基本从 **{data['char_c_to_0_before']}** 次变为 **{data['char_c_to_0_after']}** 次，说明这类字符更接近视觉不可分而不是长度问题。",
            f"- `B -> 8` 反而从 **{data['char_b_to_8_before']}** 次上升到 **{data['char_b_to_8_after']}** 次，表明当前约束更偏爱“合法但错误”的候选，这会是后续最值得继续优化的点。",
            "",
            "当前最终版本的前 5 个高频字符混淆如下：",
            "",
            "| 排名 | 目标字符 | 预测字符 | 次数 |",
            "| --- | --- | --- | ---: |",
        ]
    )

    for index, item in enumerate(top_char_confusions(final_summary), start=1):
        lines.append(f"| {index} | {item['target']} | {item['prediction']} | {item['count']} |")

    lines.extend(
        [
            "",
            "## 6. 对结果的判断",
            "",
            "这一轮下午调优已经达到比较清晰的阶段性结论：",
            "",
            "- 主瓶颈先是 OCR 域偏移，解决后端到端效果从 52.58% 快速提升到 73.35%。",
            "- 进一步的混合训练和增强，把模型从“能用”推到“比较稳”的 78% 水平。",
            "- 最后真正拉开差距的是解码和序列约束，把长序列掉位问题显著压下去，最终超过 80%。",
            "- 规则纠错在最后版本已经基本失效，说明主要收益已经前移到模型和解码层，而不是后处理字符串修补。",
            "",
            f"目前系统仍然存在 **{count_value(final_summary, 'detection_misses')}** 张检测漏检，因此不重训检测器时端到端上限仍受检测召回约束。若后续还要继续往上推，更合理的方向不是继续堆规则，而是针对 `B/8`、`C/0` 和省份字混淆做定向 hard mining 或 position-aware re-ranking。",
            "",
            "## 7. 当前可交付能力",
            "",
            "就课程实验报告而言，当前版本已经具备较完整的闭环：",
            "",
            "- 有明确 baseline 和多轮可解释的调优路线。",
            "- 有端到端指标，也有 OCR 单模块指标。",
            "- 有错误类型变化，不只是给出一个最终数字。",
            "- 有明确结论：本项目的主要收益来自分布对齐、长序列解码和 hard replay。",
            "",
            "这已经足够支撑一篇“工程实现 + 实验分析并重”的课程报告，而不需要再追求论文级模型更替。",
            "",
        ]
    )
    return "\n".join(lines)


def build_docx(markdown: str, output_path: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Pt

    document = Document()
    style = document.styles["Normal"]
    style.font.name = "PingFang SC"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
    style.font.size = Pt(11)

    def set_cell_text(cell, text: str, bold: bool = False) -> None:
        cell.text = text
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = bold
                run.font.name = "PingFang SC"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
                run.font.size = Pt(10.5)

    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        if line.startswith("# "):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(line[2:].strip())
            run.bold = True
            run.font.name = "PingFang SC"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
            run.font.size = Pt(18)
            index += 1
            continue
        if line.startswith("## "):
            heading = document.add_paragraph()
            run = heading.add_run(line[3:].strip())
            run.bold = True
            run.font.name = "PingFang SC"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
            run.font.size = Pt(14)
            index += 1
            continue
        if line.startswith("### "):
            heading = document.add_paragraph()
            run = heading.add_run(line[4:].strip())
            run.bold = True
            run.font.name = "PingFang SC"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
            run.font.size = Pt(12)
            index += 1
            continue
        if line.startswith("| "):
            table_lines = []
            while index < len(lines) and lines[index].startswith("| "):
                table_lines.append(lines[index])
                index += 1
            if len(table_lines) >= 2:
                headers = [item.strip() for item in table_lines[0].strip("|").split("|")]
                table = document.add_table(rows=1, cols=len(headers))
                table.style = "Table Grid"
                for col, header in enumerate(headers):
                    set_cell_text(table.rows[0].cells[col], header, bold=True)
                for row_line in table_lines[2:]:
                    values = [item.strip() for item in row_line.strip("|").split("|")]
                    row = table.add_row().cells
                    for col, value in enumerate(values):
                        set_cell_text(row[col], value)
                document.add_paragraph()
            continue
        if line.startswith("- "):
            paragraph = document.add_paragraph(style="List Bullet")
            run = paragraph.add_run(line[2:].strip())
            run.font.name = "PingFang SC"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
            run.font.size = Pt(11)
            index += 1
            continue
        if line:
            paragraph = document.add_paragraph()
            run = paragraph.add_run(line)
            run.font.name = "PingFang SC"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
            run.font.size = Pt(11)
        index += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the May 27 tuning report.")
    parser.add_argument(
        "--initial-summary",
        type=Path,
        default=Path("outputs/remote_artifacts/final_pipeline_rule_pipeline_summary.json"),
    )
    parser.add_argument(
        "--detected-bbox-summary",
        type=Path,
        default=Path("outputs/remote_artifacts/detected_bbox_pipeline_rule_summary.json"),
    )
    parser.add_argument(
        "--previous-summary",
        type=Path,
        default=Path("outputs/remote_artifacts/detected_mixed_pipeline_rule_detailed_summary.json"),
    )
    parser.add_argument(
        "--final-summary",
        type=Path,
        default=Path("outputs/remote_artifacts/detected_mixed_green8_hard_rule_summary.json"),
    )
    parser.add_argument(
        "--mixed-ocr-summary",
        type=Path,
        default=Path("outputs/remote_artifacts/detected_mixed_aug_ocr_summary.json"),
    )
    parser.add_argument(
        "--final-ocr-summary",
        type=Path,
        default=Path("outputs/remote_artifacts/detected_mixed_green8_hard_ocr_summary.json"),
    )
    parser.add_argument(
        "--hard-summary",
        type=Path,
        default=Path("outputs/remote_artifacts/detected_mixed_hard_mining_summary.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("docs/2026-05-27-下午调优实验报告.md"),
    )
    parser.add_argument(
        "--docx-output",
        type=Path,
        default=Path("docs/2026-05-27-下午调优实验报告.docx"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    initial_summary = load_summary(args.initial_summary)
    detected_bbox_summary = load_summary(args.detected_bbox_summary)
    previous_summary = load_summary(args.previous_summary)
    final_summary = load_summary(args.final_summary)
    mixed_ocr = load_summary(args.mixed_ocr_summary)
    final_ocr = load_summary(args.final_ocr_summary)
    hard_summary = load_summary(args.hard_summary)

    rows = [
        {
            "name": "初始端到端版本",
            "change": "YOLO + bbox 裁剪 + CRNN + 规则纠错",
            "summary": initial_summary,
        },
        {
            "name": "检测框 OCR 重训",
            "change": "检测框裁剪重建 OCR 训练集，消除域偏移",
            "summary": detected_bbox_summary,
        },
        {
            "name": "Mixed OCR",
            "change": "检测框裁剪 + 真值透视裁剪混合训练 + 更强增强",
            "summary": previous_summary,
        },
        {
            "name": "最终版本",
            "change": "224 宽输入 + beam + green8 + hard replay",
            "summary": final_summary,
        },
    ]

    data = {
        "rows": rows,
        "initial_summary": initial_summary,
        "detected_bbox_summary": detected_bbox_summary,
        "previous_summary": previous_summary,
        "final_summary": final_summary,
        "mixed_ocr": mixed_ocr,
        "final_ocr": final_ocr,
        "hard": {
            "hard_rows": int(hard_summary.get("hard_rows", 0)),
            "hard_ratio": float(hard_summary.get("hard_ratio", 0.0)),
        },
        "len_8_to_7_before": length_mismatch_count(previous_summary, 8, 7),
        "len_8_to_7_after": length_mismatch_count(final_summary, 8, 7),
        "len_8_to_6_before": length_mismatch_count(previous_summary, 8, 6),
        "len_8_to_6_after": length_mismatch_count(final_summary, 8, 6),
        "char_1_to_0_before": char_confusion_count(previous_summary, "1", "0"),
        "char_1_to_0_after": char_confusion_count(final_summary, "1", "0"),
        "char_c_to_0_before": char_confusion_count(previous_summary, "C", "0"),
        "char_c_to_0_after": char_confusion_count(final_summary, "C", "0"),
        "char_b_to_8_before": char_confusion_count(previous_summary, "B", "8"),
        "char_b_to_8_after": char_confusion_count(final_summary, "B", "8"),
    }

    markdown = build_markdown(data)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(markdown, encoding="utf-8")
    build_docx(markdown, args.docx_output)
    print(f"Saved markdown report to {args.markdown_output}")
    print(f"Saved docx report to {args.docx_output}")


if __name__ == "__main__":
    main()
