"""命令行接口.

提供 ``demo`` / ``train`` / ``predict`` / ``evaluate`` 四个子命令，
支持从任意工作目录运行（默认路径基于项目根目录解析）。
"""
import argparse
import os
import sys
from typing import Optional, Sequence

from .batch import BatchProcessor
from .dataset import generate_sample_data, load_csv, save_csv, split_data
from .models import SUPPORTED_MODELS, TextClassifier
from .pipeline import TextClassificationPipeline
from .utils import (
    MODEL_LABELS,
    format_classification_report,
    format_comparison_table,
    format_predictions,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(ROOT_DIR, "data", "sample")
DEFAULT_MODEL_PATH = os.path.join(ROOT_DIR, "models", "best.joblib")


def _ensure_utf8_output() -> None:
    """尽量让 Windows 控制台正确输出中文。"""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass


# --------------------------------------------------------------------------- #
# 子命令实现
# --------------------------------------------------------------------------- #
def cmd_demo(args: argparse.Namespace) -> int:
    """一键演示：生成数据 -> 多模型对比 -> 保存数据与模型 -> 预测展示。"""
    print("=" * 64)
    print("文本数据自动化处理与分类工具 - 一键演示")
    print("=" * 64)

    texts, labels = generate_sample_data(n_per_class=args.n_per_class)
    train_x, test_x, train_y, test_y = split_data(texts, labels, test_size=0.25)
    print(f"数据集：共 {len(texts)} 条 | 训练集 {len(train_x)} 条 | 测试集 {len(test_x)} 条")

    pipeline = TextClassificationPipeline()
    print("\n[1/4] 正在训练并对比 3 种模型 ...")
    results = pipeline.compare_models(train_x, train_y, test_x, test_y)
    print(format_comparison_table(results))

    best = pipeline.best_model_type or "nb"
    print(f"\n[2/4] 最佳模型：{MODEL_LABELS.get(best, best)}")
    print(format_classification_report(results[best]["report"]))

    print("\n[3/4] 各类别 TOP-8 特征词：")
    features = (pipeline.model or TextClassifier()).top_features_per_class(15)
    for cls, words in features.items():
        singles = [word for word, _ in words if " " not in word][:8]
        print(f"  {cls}：{', '.join(singles)}")

    save_csv(os.path.join(args.data_dir, "train.csv"), train_x, train_y)
    save_csv(os.path.join(args.data_dir, "test.csv"), test_x, test_y)
    model_path = pipeline.save_model(args.output)
    print(f"\n[4/4] 示例数据已保存到 {args.data_dir}/，模型已保存到 {model_path}")

    demo_texts = [
        "湖人队在季后赛中以大比分击败对手，詹姆斯发挥出色。",
        "华为发布新款人工智能芯片，采用先进制程工艺。",
        "央行下调基准利率，A股市场今日高开高走。",
        "新电影即将上映，主演在颁奖典礼上获得最佳演员奖。",
    ]
    print("\n预测演示：")
    print(format_predictions(demo_texts, pipeline.predict_with_confidence(demo_texts)))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """从 CSV 训练模型并保存。"""
    texts, labels = load_csv(args.data)
    if labels is None:
        print("错误：训练数据必须包含 label 列", file=sys.stderr)
        return 2
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels, model_type=args.model)
    path = pipeline.save_model(args.output)
    print(f"模型已训练并保存到：{path}")
    print(pipeline.model.summary() if pipeline.model else "")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """单条文本或 CSV 批量预测。"""
    model = TextClassifier.load(args.model)
    pipeline = TextClassificationPipeline()
    pipeline.model = model
    pipeline.best_model_type = model.model_type

    if args.text:
        texts = [args.text]
        print(format_predictions(texts, pipeline.predict_with_confidence(texts), limit=1))
    elif args.input:
        output = args.output or os.path.join(ROOT_DIR, "output", "predictions.csv")
        path = BatchProcessor(pipeline).predict_csv(args.input, output)
        print(f"批量预测完成，结果已保存到：{path}")
    else:  # pragma: no cover - argparse 已做互斥必填校验
        print("错误：请用 --text 提供文本，或用 --input 提供 CSV", file=sys.stderr)
        return 2
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """在带标签的 CSV 上评估模型。"""
    model = TextClassifier.load(args.model)
    texts, labels = load_csv(args.data)
    if labels is None:
        print("错误：评估数据必须包含 label 列", file=sys.stderr)
        return 2
    pipeline = TextClassificationPipeline()
    pipeline.model = model
    metrics = pipeline.evaluate(texts, labels)
    print(f"模型：{metrics['model']}")
    print(
        f"准确率：{metrics['accuracy']:.4f} | "
        f"Macro-F1：{metrics['macro_f1']:.4f} | "
        f"Weighted-F1：{metrics['weighted_f1']:.4f}"
    )
    print(format_classification_report(metrics["report"]))
    return 0


# --------------------------------------------------------------------------- #
# 参数解析
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="textkit",
        description="文本数据自动化处理与分类工具：清洗、分词、TF-IDF、多模型分类、批量处理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python run.py demo\n"
            "  python run.py train --data data/sample/train.csv --model nb\n"
            "  python run.py predict --text '湖人队夺得总冠军'\n"
            "  python run.py predict --input data/sample/test.csv --output output/pred.csv\n"
            "  python run.py evaluate --data data/sample/test.csv"
        ),
    )
    sub = parser.add_subparsers(dest="command", help="可用子命令")

    p_demo = sub.add_parser("demo", help="一键演示完整流程")
    p_demo.add_argument("--n-per-class", type=int, default=50, help="每类样本数（默认 50）")
    p_demo.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="示例数据保存目录")
    p_demo.add_argument("--output", default=DEFAULT_MODEL_PATH, help="最佳模型保存路径")
    p_demo.set_defaults(func=cmd_demo)

    p_train = sub.add_parser("train", help="从 CSV 训练模型")
    p_train.add_argument("--data", required=True, help="训练 CSV（需含 text、label 列）")
    p_train.add_argument("--model", choices=SUPPORTED_MODELS, default="nb", help="模型类型")
    p_train.add_argument("--output", default=DEFAULT_MODEL_PATH, help="模型保存路径")
    p_train.set_defaults(func=cmd_train)

    p_predict = sub.add_parser("predict", help="预测单条文本或批量 CSV")
    p_predict.add_argument("--model", default=DEFAULT_MODEL_PATH, help="模型路径")
    group = p_predict.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="待分类的单条文本")
    group.add_argument("--input", help="待分类的 CSV 文件")
    p_predict.add_argument("--output", help="批量预测输出 CSV 路径")
    p_predict.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate", help="在带标签 CSV 上评估模型")
    p_eval.add_argument("--model", default=DEFAULT_MODEL_PATH, help="模型路径")
    p_eval.add_argument("--data", required=True, help="测试 CSV（需含 text、label 列）")
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。"""
    _ensure_utf8_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args) or 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
