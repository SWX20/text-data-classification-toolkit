"""库使用示例：用 textkit 完成一次完整的文本分类实验.

运行方式（项目根目录执行）：
    python examples/demo.py
"""
import os
import sys

# 允许从任意工作目录运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from textkit.dataset import generate_sample_data, split_data
from textkit.pipeline import TextClassificationPipeline
from textkit.preprocessing import preprocess_text
from textkit.utils import (
    format_classification_report,
    format_comparison_table,
    format_predictions,
)


def main() -> None:
    # 1) 准备数据：生成四类中文文本并按 3:1 划分训练/测试集
    texts, labels = generate_sample_data(n_per_class=60)
    train_x, test_x, train_y, test_y = split_data(texts, labels, test_size=0.25)
    print(f"样本总数：{len(texts)} | 训练集：{len(train_x)} | 测试集：{len(test_x)}\n")

    # 2) 单条文本预处理演示
    raw = "华为发布新一代人工智能芯片，采用先进制程工艺，性能大幅提升！"
    print("原始文本：", raw)
    print("预处理后：", preprocess_text(raw, return_string=True), "\n")

    # 3) 一键训练并对比三种模型
    pipeline = TextClassificationPipeline()
    results = pipeline.compare_models(train_x, train_y, test_x, test_y)
    print(format_comparison_table(results))
    print(f"\n最佳模型：{pipeline.best_model_type}\n")

    # 4) 查看最佳模型的详细分类报告
    best = pipeline.best_model_type or "nb"
    print(format_classification_report(results[best]["report"]), "\n")

    # 5) 对任意新文本进行分类预测
    samples = [
        "曼联在英超联赛中大胜对手，前锋梅开二度。",
        "谷歌推出新的深度学习算法，在自然语言任务上表现优异。",
        "A股市场今日震荡整理，沪指收盘小幅上涨。",
        "热门综艺节目开播，明星嘉宾的精彩表现引发热议。",
    ]
    print("新文本预测：")
    print(format_predictions(samples, pipeline.predict_with_confidence(samples)))

    # 6) 保存模型供后续复用
    model_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models",
        "demo_model.joblib",
    )
    pipeline.save_model(model_path)
    print(f"\n模型已保存：{model_path}")


if __name__ == "__main__":
    main()
