"""结果格式化与展示工具."""
from typing import Dict, List, Optional, Sequence

# 模型展示用的友好名称
MODEL_LABELS = {"nb": "朴素贝叶斯(NB)", "svm": "线性SVM", "lr": "逻辑回归(LR)"}


def format_comparison_table(results: Dict[str, Dict]) -> str:
    """将多模型评估结果格式化为对齐的表格字符串。"""
    header = f"{'模型':<16}{'准确率':>10}{'Macro-F1':>12}{'Weighted-F1':>14}"
    lines = [header, "-" * 62]
    for key, metrics in results.items():
        name = MODEL_LABELS.get(key, key)
        lines.append(
            f"{name:<16}{metrics['accuracy']:>10.4f}"
            f"{metrics['macro_f1']:>12.4f}{metrics['weighted_f1']:>14.4f}"
        )
    return "\n".join(lines)


def format_classification_report(report: Dict) -> str:
    """将 sklearn 的 classification_report(output_dict=True) 格式化为表格。"""
    lines = [
        f"{'类别':<14}{'精确率':>10}{'召回率':>10}{'F1':>10}{'样本数':>10}",
        "-" * 54,
    ]
    for label, values in report.items():
        if not isinstance(values, dict):
            continue
        lines.append(
            f"{label:<14}{values.get('precision', 0):>10.4f}"
            f"{values.get('recall', 0):>10.4f}"
            f"{values.get('f1-score', 0):>10.4f}"
            f"{int(values.get('support', 0)):>10}"
        )
    return "\n".join(lines)


def format_predictions(
    texts: Sequence[str],
    results: Sequence[tuple],
    limit: int = 10,
) -> str:
    """格式化预测结果，混淆长文本并可选置信度。"""
    lines = []
    for i, (text, (label, confidence)) in enumerate(zip(texts, results)):
        if i >= limit:
            break
        short = text if len(text) <= 40 else text[:40] + "..."
        conf = "N/A" if confidence is None else f"{confidence:.3f}"
        lines.append(f"[{i + 1:>2}] {short:<44} -> {label} (置信度 {conf})")
    return "\n".join(lines)


def pick_best(results: Dict[str, Dict], metric: str = "accuracy") -> str:
    """返回指定指标得分最高的模型类型。"""
    return max(results, key=lambda k: results[k][metric])
