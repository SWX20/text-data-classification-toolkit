"""结果格式化与展示工具."""
from typing import Dict, Sequence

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


def format_cross_validation(results: Dict[str, Dict]) -> str:
    """格式化交叉验证均值与标准差。"""
    lines = [
        f"{'模型':<16}{'Accuracy':>18}{'Macro-F1':>18}",
        "-" * 52,
    ]
    for key, metrics in results.items():
        name = MODEL_LABELS.get(key, key)
        lines.append(
            f"{name:<16}"
            f"{metrics['accuracy_mean']:.4f} ± {metrics['accuracy_std']:.4f}"
            f"{metrics['macro_f1_mean']:>7.4f} ± {metrics['macro_f1_std']:.4f}"
        )
    return "\n".join(lines)


def format_dataset_profile(profile: Dict) -> str:
    """格式化数据集质量诊断结果。"""
    lines = [
        f"样本数：{profile['sample_count']}",
        f"类别数：{profile['class_count'] if profile['class_count'] is not None else '无标签'}",
        f"空文本：{profile['empty_text_count']}",
        f"重复文本：{profile['duplicate_count']} ({profile['duplicate_ratio']:.2%})",
        (
            f"文本长度：平均 {profile['avg_char_length']:.1f}，"
            f"最短 {profile['min_char_length']}，最长 {profile['max_char_length']}"
        ),
    ]
    distribution = profile.get("class_distribution")
    if distribution:
        lines.append(
            "类别分布："
            + "，".join(f"{label}={count}" for label, count in distribution.items())
        )
        lines.append(
            f"类别不平衡比：{profile['imbalance_ratio']:.2f}:1"
        )
    return "\n".join(lines)


def format_overlap_report(overlap: Dict) -> str:
    """格式化训练集与测试集重复检查结果。"""
    return (
        f"训练集重叠样本：{overlap['train_overlap_count']}"
        f"/{overlap['train_sample_count']} 行"
        f"（{overlap['train_overlap_ratio']:.2%}）\n"
        f"测试集重叠样本：{overlap['test_overlap_count']}"
        f"/{overlap['test_sample_count']} 行"
        f"（{overlap['test_overlap_ratio']:.2%}）\n"
        f"唯一重复文本：{overlap['unique_overlap_count']} 种"
        f"（训练集唯一文本 {overlap['unique_train_overlap_ratio']:.2%}，"
        f"测试集唯一文本 {overlap['unique_test_overlap_ratio']:.2%}）"
    )


def format_near_overlap_report(overlap: Dict) -> str:
    """格式化训练集与测试集近重复检查结果。"""
    return (
        f"近重复检测阈值：{overlap['threshold']:.2f}\n"
        f"测试集近重复样本：{overlap['near_overlap_count']} 条"
        f"（{overlap['near_overlap_ratio']:.2%}）\n"
        f"其中完全重复 {overlap['exact_duplicate_count']} 条，"
        f"非完全近重复 {overlap['near_duplicate_only_count']} 条"
    )
