from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .config import load_config, save_json

ORDER = ["gru_no_attention", "gru_attention", "transformer"]
LABELS = {
    "gru_no_attention": "GRU Seq2Seq",
    "gru_attention": "GRU + Attention",
    "transformer": "Transformer",
}


def register_chinese_font() -> str:
    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    ]
    for path in candidates:
        if path.exists():
            try:
                pdfmetrics.registerFont(TTFont("Chinese", str(path)))
                return "Chinese"
            except Exception:
                continue
    return "Helvetica"


def collect(project_root: Path, config_dir: Path) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for name in ORDER:
        run_dir = project_root / "runs" / name
        config = load_config(config_dir / f"{name}.yaml")
        history_path = run_dir / "history.json"
        metrics_path = run_dir / "test" / "metrics.json"
        metadata_path = run_dir / "metadata.json"
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        best = max(history, key=lambda item: float(item.get("valid_bleu_4", -1))) if history else {}
        rows.append(
            {
                "name": name,
                "label": LABELS[name],
                "parameters": metadata.get("parameters", math.nan),
                "train_seconds": history[-1].get("cumulative_seconds", math.nan) if history else math.nan,
                "best_epoch": best.get("epoch", math.nan),
                "valid_bleu_4": best.get("valid_bleu_4", math.nan),
                "test_bleu_1": metrics.get("bleu_1", math.nan),
                "test_bleu_2": metrics.get("bleu_2", math.nan),
                "test_bleu_4": metrics.get("bleu_4", math.nan),
                "rouge_l": metrics.get("rouge_l", math.nan),
                "bertscore_f1": metrics.get("bertscore_f1", math.nan),
                "history": history,
                "config": config,
            }
        )
    table = pd.DataFrame([{key: value for key, value in row.items() if key not in {"history", "config"}} for row in rows])
    return rows, table


def plot_outputs(rows: list[dict[str, Any]], table: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    files: dict[str, Path] = {}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for row in rows:
        history = row["history"]
        if not history:
            continue
        epochs = [item["epoch"] for item in history]
        axes[0].plot(epochs, [item["train_loss"] for item in history], label=row["label"])
        axes[1].plot(epochs, [item["valid_bleu_4"] for item in history], label=row["label"])
    axes[0].set(xlabel="Epoch", ylabel="Training loss", title="Training loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation BLEU-4", title="Validation BLEU-4")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    files["curves"] = output_dir / "training_curves.png"
    fig.savefig(files["curves"], dpi=180)
    plt.close(fig)

    available = table.dropna(subset=["test_bleu_4"])
    if not available.empty:
        metrics = ["test_bleu_1", "test_bleu_2", "test_bleu_4", "rouge_l", "bertscore_f1"]
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        x = range(len(metrics))
        width = 0.24
        for offset, (_, row) in enumerate(available.iterrows()):
            ax.bar(
                [value + (offset - 1) * width for value in x],
                [
                    row[metric]
                    if metric.startswith("test_bleu")
                    else row[metric] * 100
                    for metric in metrics
                ],
                width,
                label=row["label"],
            )
        ax.set_xticks(list(x), ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Score (%)")
        ax.legend()
        fig.tight_layout()
        files["metrics"] = output_dir / "test_metrics.png"
        fig.savefig(files["metrics"], dpi=180)
        plt.close(fig)
    return files


def format_value(value: Any, decimals: int = 3) -> str:
    try:
        if math.isnan(float(value)):
            return "—"
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def attention_heatmap(project_root: Path, output_dir: Path) -> Path | None:
    try:
        import torch
        from .checkpoint import _validate_checkpoint
        from .config import config_fingerprint
        from .data import load_processed, tokenize
        from .models import build_model

        config = load_config(Path("configs/gru_attention.yaml"))
        run_dir = project_root / "runs" / "gru_attention"
        checkpoint = _validate_checkpoint(
            run_dir / "best.pt", config_fingerprint(config)
        )
        vocabulary, _, texts = load_processed(config, project_root)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(config, len(vocabulary)).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()

        candidates: list[tuple[int, float]] = []
        predictions_path = run_dir / "test" / "predictions.csv"
        score_by_index: dict[int, float] = {}
        if predictions_path.exists():
            predictions = pd.read_csv(predictions_path)
            score_by_index = {
                int(index): float(value)
                for index, value in enumerate(predictions["rouge_l"].fillna(0.0))
            }
        for index, row in enumerate(texts["test"]):
            source_tokens = tokenize(row["source"])
            target_tokens = tokenize(row["target"])
            if 6 <= len(source_tokens) <= 11 and 5 <= len(target_tokens) <= 9:
                candidates.append((index, score_by_index.get(index, 0.0)))
        if not candidates:
            return None
        selected = max(candidates, key=lambda item: (item[1], -len(tokenize(texts["test"][item[0]]["source"]))))[0]
        source_tokens = tokenize(texts["test"][selected]["source"])
        source_ids = vocabulary.encode(source_tokens, int(config["data"]["max_source_length"]))
        source_tensor = torch.tensor([source_ids], dtype=torch.long, device=device)
        generated, weights = model.greedy_decode(
            source_tensor, int(config["evaluation"]["generation_max_length"])
        )
        if weights is None:
            return None
        weights = weights[0].detach().float().cpu().numpy()
        generated_ids = generated[0, 1 : 1 + weights.shape[0]].cpu().tolist()
        generated_tokens = [
            vocabulary.itos[index] if 0 <= index < len(vocabulary.itos) else "<unk>"
            for index in generated_ids
        ]
        while generated_tokens and generated_tokens[-1] in {"<pad>", "<eos>"}:
            generated_tokens.pop()
        weights = weights[: len(generated_tokens)]
        source_labels = ["<bos>", *source_tokens[: max(0, len(source_ids) - 2)], "<eos>"]
        columns = min(len(source_labels), weights.shape[1])
        source_labels = source_labels[:columns]
        weights = weights[:, :columns]

        fig_width = max(7.2, min(10.0, 0.62 * columns + 3.0))
        fig, ax = plt.subplots(figsize=(fig_width, max(3.0, 0.38 * len(generated_tokens) + 1.5)))
        image = ax.imshow(weights, aspect="auto", cmap="Blues", vmin=0.0)
        ax.set_xticks(range(columns), source_labels, rotation=35, ha="right")
        ax.set_yticks(range(len(generated_tokens)), generated_tokens)
        ax.set_xlabel("Source token")
        ax.set_ylabel("Generated token")
        ax.set_title("Bahdanau attention for one test example")
        fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Weight")
        fig.tight_layout()
        path = output_dir / "attention_heatmap.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return path
    except Exception as exc:
        print(f"Attention heatmap skipped: {exc}")
        return None


def qualitative_examples(project_root: Path, count: int = 2) -> list[dict[str, str]]:
    tables: dict[str, pd.DataFrame] = {}
    for name in ORDER:
        path = project_root / "runs" / name / "test" / "predictions.csv"
        if path.exists():
            tables[name] = pd.read_csv(path)
    if "transformer" not in tables or "gru_no_attention" not in tables:
        return []
    transformer = tables["transformer"]
    baseline = tables["gru_no_attention"]
    common = min(len(transformer), len(baseline))
    ranked: list[tuple[float, int]] = []
    for index in range(common):
        improved = float(transformer.loc[index, "rouge_l"]) - float(baseline.loc[index, "rouge_l"])
        if transformer.loc[index, "prediction"] != baseline.loc[index, "prediction"]:
            ranked.append((improved, index))
    ranked.sort(reverse=True)
    selected: list[dict[str, str]] = []
    for _, index in ranked:
        source = str(transformer.loc[index, "source"])
        reference = str(transformer.loc[index, "reference"])
        if len(source.split()) > 18 or len(reference.split()) > 18:
            continue
        item = {"source": source, "reference": reference}
        for name in ORDER:
            if name in tables:
                item[name] = str(tables[name].loc[index, "prediction"])
        selected.append(item)
        if len(selected) >= count:
            break
    return selected


def build_pdf(
    rows: list[dict[str, Any]],
    images: dict[str, Path],
    examples: list[dict[str, str]],
    output: Path,
) -> None:
    font = register_chinese_font()
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName=font, fontSize=18, leading=25, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="ReportBody", parent=styles["BodyText"], fontName=font, fontSize=9.3, leading=14.5, firstLineIndent=18))
    styles.add(ParagraphStyle(name="Small", parent=styles["ReportBody"], fontSize=8.2, leading=12, firstLineIndent=0))
    styles.add(ParagraphStyle(name="HeadingCN", parent=styles["Heading2"], fontName=font, fontSize=12.5, leading=18, spaceBefore=7, spaceAfter=4))
    stories: list[Any] = [Paragraph("当代人工智能作业四：Seq2Seq 实验报告", styles["ReportTitle"]), Spacer(1, 5 * mm)]
    stories.append(Paragraph("1　实验任务与方法", styles["HeadingCN"]))
    stories.append(Paragraph(
        "本实验在 Multi30k 英译德数据上比较循环神经网络序列到序列模型与 Transformer。数据保持原始 train、validation、test 划分；训练集共 29,000 句，验证集 1,014 句，测试集 1,000 句。正文生成时将大小写统一为小写，以正则表达式切分单词和标点，并仅依据训练集建立容量不超过 16,000 的共享词表。输入句与目标句分别截断到 64 个词元，加入句首和句末标记，训练时使用教师强制并按解码步线性退火。", styles["ReportBody"]))
    stories.append(Paragraph(
        "GRU 模型采用 2 层单向编码器与 2 层解码器，嵌入维度 128、隐藏维度 192。无注意力版本把解码器末层状态作为固定上下文；注意力版本使用 Bahdanau 加性注意力，在每个解码步对编码器状态重新加权，并同时输出词元级对齐权重。Transformer 自行组合词嵌入、正弦位置编码、掩码多头自注意力、交叉注意力、前馈网络、残差连接与层归一化，使用 4 层编码器、4 层解码器、8 个注意力头，前馈维度为 1,024。", styles["ReportBody"]))
    stories.append(Paragraph(
        "三个模型统一使用 AdamW、余弦学习率衰减、预热、梯度裁剪、标签平滑与验证集 BLEU-4 早停。训练脚本逐 epoch 原子写入检查点，并累计实际训练耗时；评测脚本对 best.pt 执行贪心解码。BLEU-1、BLEU-2、BLEU-4 由 SacreBLEU 在语料级计算，ROUGE-L 报告逐句 F1 均值，BERTScore 使用 microsoft/deberta-large-mnli 默认参数并报告平均 F1。", styles["ReportBody"]))
    stories.append(Paragraph("2　模型规模与训练结果", styles["HeadingCN"]))
    header = ["模型", "参数量", "训练时间/s", "最佳轮次", "验证 BLEU-4"]
    data = [header] + [
        [
            row["label"],
            "—" if math.isnan(float(row["parameters"])) else f"{int(row['parameters']):,}",
            format_value(row["train_seconds"], 1),
            "—" if math.isnan(float(row["best_epoch"])) else str(int(row["best_epoch"])),
            format_value(row["valid_bleu_4"], 2),
        ]
        for row in rows
    ]
    table = Table(data, colWidths=[45 * mm, 29 * mm, 30 * mm, 22 * mm, 30 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e2f3")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    stories.append(table)
    if "curves" in images:
        stories.append(Spacer(1, 3 * mm))
        stories.append(Image(str(images["curves"]), width=172 * mm, height=63.5 * mm))
        stories.append(Paragraph("图 1　训练损失与验证集 BLEU-4 随 epoch 的变化。", styles["Small"]))
    stories.append(PageBreak())
    stories.append(Paragraph("3　测试集统一评估", styles["HeadingCN"]))
    if "metrics" in images:
        stories.append(Image(str(images["metrics"]), width=165 * mm, height=79 * mm))
    header = ["模型", "BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore F1"]
    data = [header] + [
        [row["label"], format_value(row["test_bleu_1"], 2), format_value(row["test_bleu_2"], 2), format_value(row["test_bleu_4"], 2), format_value(row["rouge_l"], 3), format_value(row["bertscore_f1"], 3)]
        for row in rows
    ]
    table = Table(data, colWidths=[42 * mm, 23 * mm, 23 * mm, 23 * mm, 25 * mm, 34 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e2f3")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    stories.append(table)
    best = max(rows, key=lambda row: float(row["test_bleu_4"]) if not math.isnan(float(row["test_bleu_4"])) else -1)
    stories.append(Paragraph("4　结果分析与模型比较", styles["HeadingCN"]))
    stories.append(Paragraph(
        f"在当前固定配置与同一测试集下，测试 BLEU-4 最高的是 {best['label']}。循环模型逐词递归更新隐藏状态，参数利用率较高，但长距离信息必须经过固定维度的状态传递；加入 Bahdanau 注意力后，解码器可以直接访问每个源位置，因而对齐更灵活。Transformer 的自注意力使任意两个位置之间只经过一次注意力运算，同时并行处理整个序列，训练吞吐通常更高；但自注意力对数据量、学习率预热和正则化更敏感，在较小语料上未必能转化为更高的 BLEU。", styles["ReportBody"]))
    ranked = sorted(rows, key=lambda row: float(row["test_bleu_4"]) if not math.isnan(float(row["test_bleu_4"])) else -1, reverse=True)
    if not math.isnan(float(ranked[0]["test_bleu_4"])):
        gap = float(ranked[0]["test_bleu_4"]) - float(ranked[-1]["test_bleu_4"])
        stories.append(Paragraph(
            f"本次测试中第一名与第三名的 BLEU-4 相差 {gap:.2f} 分。该差距应结合图 1 的收敛速度和表 1 的参数量判断，而不能只归因于模型类别：若某模型更早达到验证峰值，说明它在当前学习率和轮数预算下优化更稳定；若参数量更高但验证提升有限，则表明额外容量没有有效转化为泛化能力。", styles["ReportBody"]))
    stories.append(Paragraph(
        "输出样例显示三类错误值得区分：词义正确但词形或语序不同，主要降低 BLEU；关键实体遗漏会造成 ROUGE-L 与 BERTScore 同时下降；句子整体可理解但出现重复词，则通常暴露解码端的暴露偏差。BERTScore 对同义改写的容忍度高于词面 BLEU，因此两者出现分歧时，应结合生成文本判断是合理的语义改写还是指标对表面差异不敏感。", styles["ReportBody"]))
    if examples:
        stories.append(Paragraph("5　输出示例与注意力可视化", styles["HeadingCN"]))
        stories.append(Paragraph(
            "下表选取 Transformer 相对无注意力模型改善最明显且句子长度适中的测试样本。三种模型读取相同输入并使用各自的最佳验证检查点，因此可以直接观察注意力与交叉注意力带来的词序和词形变化。", styles["ReportBody"]))
        for number, example in enumerate(examples, start=1):
            example_data = [
                [Paragraph("输入", styles["Small"]), Paragraph(example["source"], styles["Small"])],
                [Paragraph("参考", styles["Small"]), Paragraph(example["reference"], styles["Small"])],
            ]
            for name in ORDER:
                if name in example:
                    example_data.append(
                        [Paragraph(LABELS[name], styles["Small"]), Paragraph(example[name], styles["Small"])]
                    )
            example_table = Table(example_data, colWidths=[31 * mm, 141 * mm])
            example_table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), font),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f8")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b7c3d0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            stories.append(Paragraph(f"样例 {number}", styles["Small"]))
            stories.append(example_table)
            stories.append(Spacer(1, 2 * mm))
        if "attention" in images:
            stories.append(Image(str(images["attention"]), width=172 * mm, height=76 * mm))
            stories.append(Paragraph(
                "图 3　带注意力 GRU 在一个测试样本上的词元级对齐权重。颜色越深表示当前生成词对相应源词的依赖越强；专名、数词和短语边界通常形成较集中的对角或局部对齐。", styles["Small"]))
    stories.append(Paragraph("6　可复现性与结论", styles["HeadingCN"]))
    stories.append(Paragraph(
        "源码固定随机种子并记录设备、依赖版本、参数量与配置指纹。检查点包含模型、优化器、调度器、随机状态和累计耗时，可在一轮结束后中断恢复；配置或词表不一致时拒绝加载，避免静默续训错误。本实验的局限是只使用单一随机种子且训练预算有限，排行榜中的微小差异不宜解释为稳定优势。后续可采用 3 个随机种子报告均值与标准差，尝试 BPE 子词、束搜索、标签平滑和 dropout 系统调参，并在保持参数量接近的条件下比较不同注意力头数与层数。", styles["ReportBody"]))
    document = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm, title="Seq2Seq 实验报告", author="")
    document.build(stories)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="artifacts")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--output", default="report")
    args = parser.parse_args()
    output_dir = Path(args.output)
    rows, table = collect(Path(args.project_root), Path(args.config_dir))
    images = plot_outputs(rows, table, output_dir)
    heatmap = attention_heatmap(Path(args.project_root), output_dir)
    if heatmap is not None:
        images["attention"] = heatmap
    examples = qualitative_examples(Path(args.project_root))
    table.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")
    save_json(output_dir / "summary.json", table.replace({float("nan"): None}).to_dict(orient="records"))
    build_pdf(rows, images, examples, output_dir / "report.pdf")
    print(f"Report written to {output_dir / 'report.pdf'}")


if __name__ == "__main__":
    main()
