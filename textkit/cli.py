"""命令行接口.

提供 ``demo`` / ``train`` / ``predict`` / ``evaluate`` 四个子命令，
支持从任意工作目录运行（默认路径基于项目根目录解析）。
"""
import argparse
import json
import logging
import os
import sys
import tempfile
from typing import Optional, Sequence

from .batch import BatchProcessor
from .dataset import (
    analyze_near_text_overlap,
    analyze_text_overlap,
    deduplicate_dataset,
    generate_sample_data,
    load_csv,
    profile_dataset,
    remove_near_train_test_overlap,
    remove_train_test_overlap,
    save_csv,
    split_data,
)
from .models import SUPPORTED_MODELS, TextClassifier
from .pipeline import TextClassificationPipeline
from .utils import (
    MODEL_LABELS,
    format_classification_report,
    format_comparison_table,
    format_cross_validation,
    format_dataset_profile,
    format_near_overlap_report,
    format_overlap_report,
    format_predictions,
)

SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_workspace_root() -> str:
    """确定源码工作区或当前用户工作目录。"""
    configured_root = os.getenv("TEXTKIT_WORKSPACE")
    if configured_root:
        return configured_root
    if os.path.isfile(os.path.join(SOURCE_ROOT, "setup.py")):
        return SOURCE_ROOT
    return os.getcwd()


ROOT_DIR = _resolve_workspace_root()
DEFAULT_DATA_DIR = os.path.join(ROOT_DIR, "data", "sample")
DEFAULT_MODEL_PATH = os.path.join(ROOT_DIR, "models", "best.joblib")
DEFAULT_REPORT_DIR = os.path.join(ROOT_DIR, "reports")


def _ensure_utf8_output() -> None:
    """尽量让 Windows 控制台的标准输出和错误输出正确显示中文。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def _configure_logging(verbose: bool = False) -> None:
    """配置命令行日志。"""
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("jieba").setLevel(logging.WARNING)


def _load_pipeline_model(path: str) -> TextClassificationPipeline:
    """加载模型及其预处理配置。"""
    return TextClassificationPipeline.load_pipeline(path)


def _normalize_extensions(value: str) -> tuple[str, ...]:
    """规范化逗号分隔的文件后缀。"""
    extensions = []
    for item in value.split(","):
        extension = item.strip()
        if not extension:
            continue
        extensions.append(extension if extension.startswith(".") else "." + extension)
    return tuple(extensions)


def _ensure_matching_classes(
    train_labels: Sequence[str],
    test_labels: Sequence[str],
    stage: str,
) -> None:
    """校验训练集和测试集类别集合一致。"""
    train_classes = set(train_labels)
    test_classes = set(test_labels)
    if train_classes == test_classes:
        return
    missing = sorted(train_classes - test_classes)
    extra = sorted(test_classes - train_classes)
    raise ValueError(
        f"{stage}训练集与测试集类别不一致：缺少={missing}，新增={extra}"
    )


def _write_json(path: str, payload: dict) -> str:
    """写入 UTF-8 JSON 报告。"""
    return _write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2),
    )


def _write_text(path: str, content: str) -> str:
    """原子写入 UTF-8 文本报告。"""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.",
        suffix=".tmp",
        dir=parent or None,
    )
    os.close(file_descriptor)
    try:
        with open(temporary_path, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
        raise
    return path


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
    if args.deduplicate:
        texts, labels, dedup_report = deduplicate_dataset(texts, labels)
        print(
            f"去重完成：移除 {dedup_report['removed_count']} 条重复样本，"
            f"其中标签冲突 {dedup_report['label_conflict_count']} 条"
        )
    pipeline = TextClassificationPipeline(
        analyzer=args.feature_mode,
        class_weight="balanced" if args.balanced else None,
    )
    if args.cv > 1:
        print(f"执行 {args.cv} 折分层交叉验证 ...")
        cv_results = pipeline.cross_validate(texts, labels, cv=args.cv)
        print(format_cross_validation(cv_results))
    pipeline.fit(texts, labels, model_type=args.model)
    path = pipeline.save_model(args.output)
    print(f"模型已训练并保存到：{path}")
    print(pipeline.model.summary() if pipeline.model else "")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """单条文本、CSV 或目录批量预测。"""
    pipeline = _load_pipeline_model(args.model)

    if args.text:
        texts = [args.text]
        print(format_predictions(texts, pipeline.predict_with_confidence(texts), limit=1))
        if args.explain:
            explanations = pipeline.explain_predictions(texts)
            features = explanations[0]["top_features"]
            print(
                "主要依据："
                + "，".join(
                    f"{item['feature']}({item['weight']:.4f})" for item in features
                )
            )
    elif args.input:
        output = args.output or os.path.join(ROOT_DIR, "output", "predictions.csv")
        path = BatchProcessor(pipeline).predict_csv(
            args.input,
            output,
            dry_run=args.dry_run,
            overwrite=args.force,
        )
        action = "预览完成" if args.dry_run else "批量预测完成"
        print(f"{action}，目标文件：{path}")
    elif args.input_dir:
        output = args.output or os.path.join(ROOT_DIR, "output", "directory_predictions.csv")
        exts = _normalize_extensions(args.exts)
        path = BatchProcessor(pipeline).predict_directory(
            args.input_dir,
            output,
            exts=exts,
            dry_run=args.dry_run,
            overwrite=args.force,
        )
        action = "预览完成" if args.dry_run else "目录批量预测完成"
        print(f"{action}，结果文件：{path}")
    else:  # pragma: no cover - argparse 已做互斥必填校验
        print(
            "错误：请用 --text、--input 或 --input-dir 提供输入",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """在带标签的 CSV 上评估模型。"""
    pipeline = _load_pipeline_model(args.model)
    texts, labels = load_csv(args.data)
    if labels is None:
        print("错误：评估数据必须包含 label 列", file=sys.stderr)
        return 2
    metrics = pipeline.evaluate(texts, labels)
    print(f"模型：{metrics['model']}")
    print(
        f"准确率：{metrics['accuracy']:.4f} | "
        f"Macro-F1：{metrics['macro_f1']:.4f} | "
        f"Weighted-F1：{metrics['weighted_f1']:.4f}"
    )
    print(format_classification_report(metrics["report"]))
    if metrics["top_confusions"]:
        print("\n主要混淆：")
        for item in metrics["top_confusions"][:5]:
            print(
                f"  {item['actual']} -> {item['predicted']}：{item['count']} 条"
            )
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    """诊断文本数据质量和潜在数据泄漏。"""
    texts, labels = load_csv(args.data, text_col=args.text_col, label_col=args.label_col)
    profile = profile_dataset(texts, labels)
    payload = {"file": os.path.abspath(args.data), "profile": profile}

    print(format_dataset_profile(profile))
    if args.test:
        test_texts, _ = load_csv(
            args.test, text_col=args.text_col, label_col=args.label_col
        )
        overlap = analyze_text_overlap(texts, test_texts)
        payload["train_test_overlap"] = overlap
        print("\n" + format_overlap_report(overlap))
        if args.near_duplicates:
            near_overlap = analyze_near_text_overlap(
                texts,
                test_texts,
                threshold=args.similarity_threshold,
            )
            payload["train_test_near_overlap"] = near_overlap
            print("\n" + format_near_overlap_report(near_overlap))
    elif args.near_duplicates:
        raise ValueError("--near-duplicates 必须与 --test 一起使用")

    if args.output:
        path = _write_json(args.output, payload)
        print(f"\n诊断报告已保存到：{path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """执行数据诊断、交叉验证、多模型对比和报告导出。"""
    train_texts, train_labels = load_csv(
        args.train, text_col=args.text_col, label_col=args.label_col
    )
    test_texts, test_labels = load_csv(
        args.test, text_col=args.text_col, label_col=args.label_col
    )
    if train_labels is None or test_labels is None:
        print("错误：训练集和测试集都必须包含标签列", file=sys.stderr)
        return 2
    _ensure_matching_classes(train_labels, test_labels, "原始数据")

    original_train_count = len(train_texts)
    original_test_count = len(test_texts)
    cleaning_report = {}
    if args.deduplicate:
        train_texts, train_labels, train_dedup = deduplicate_dataset(
            train_texts, train_labels
        )
        cleaning_report["train_deduplication"] = train_dedup
    if args.drop_overlap:
        test_texts, test_labels, overlap_removal = remove_train_test_overlap(
            train_texts, test_texts, test_labels
        )
        cleaning_report["test_overlap_removal"] = overlap_removal
    if args.drop_near_overlap:
        test_texts, test_labels, near_overlap_removal = (
            remove_near_train_test_overlap(
                train_texts,
                test_texts,
                test_labels,
                threshold=args.similarity_threshold,
                max_features=args.max_features,
            )
        )
        cleaning_report["test_near_overlap_removal"] = near_overlap_removal

    _ensure_matching_classes(train_labels, test_labels, "清理后")
    train_profile = profile_dataset(train_texts, train_labels)
    test_profile = profile_dataset(test_texts, test_labels)
    overlap = analyze_text_overlap(train_texts, test_texts)
    print(
        f"清理后样本：训练集 {len(train_texts)}/{original_train_count}，"
        f"测试集 {len(test_texts)}/{original_test_count}"
    )
    print("训练集数据画像：")
    print(format_dataset_profile(train_profile))
    print("\n" + format_overlap_report(overlap))

    pipeline = TextClassificationPipeline(
        analyzer=args.feature_mode,
        class_weight="balanced" if args.balanced else None,
        max_features=args.max_features,
    )
    cv_results = {}
    if args.cv > 1:
        print(f"\n执行 {args.cv} 折分层交叉验证 ...")
        cv_results = pipeline.cross_validate(
            train_texts, train_labels, cv=args.cv
        )
        print(format_cross_validation(cv_results))

    print("\n执行留出集模型对比 ...")
    results = pipeline.compare_models(
        train_texts,
        train_labels,
        test_texts,
        test_labels,
        selection_metric=args.metric,
    )
    print(format_comparison_table(results))
    best = pipeline.best_model_type or "nb"
    print(f"\n最佳模型：{MODEL_LABELS.get(best, best)}")
    print(format_classification_report(results[best]["report"]))
    if results[best]["top_confusions"]:
        print("\n主要混淆：")
        for item in results[best]["top_confusions"][:5]:
            print(
                f"  {item['actual']} -> {item['predicted']}：{item['count']} 条"
            )

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = pipeline.save_model(os.path.join(args.output_dir, "best_model.joblib"))
    payload = {
        "dataset": {
            "train_file": os.path.abspath(args.train),
            "test_file": os.path.abspath(args.test),
            "train_profile": train_profile,
            "test_profile": test_profile,
            "train_test_overlap": overlap,
            "cleaning": cleaning_report,
        },
        "config": {
            "feature_mode": args.feature_mode,
            "max_features": args.max_features,
            "balanced": args.balanced,
            "selection_metric": args.metric,
            "cv": args.cv,
            "deduplicate": args.deduplicate,
            "drop_overlap": args.drop_overlap,
            "drop_near_overlap": args.drop_near_overlap,
            "similarity_threshold": args.similarity_threshold,
        },
        "cross_validation": cv_results,
        "holdout_results": results,
        "best_model": best,
        "model_path": os.path.abspath(model_path),
    }
    json_path = _write_json(
        os.path.join(args.output_dir, "benchmark.json"), payload
    )

    markdown_lines = [
        "# 文本分类基准报告",
        "",
        "## 数据集",
        "",
        format_dataset_profile(train_profile),
        "",
        format_overlap_report(overlap),
        "",
        "## 留出集对比",
        "",
        "```text",
        format_comparison_table(results),
        "```",
        "",
        f"最佳模型：{MODEL_LABELS.get(best, best)}",
        "",
        "## 最佳模型详情",
        "",
        "```text",
        format_classification_report(results[best]["report"]),
        "```",
    ]
    if cv_results:
        markdown_lines.extend(
            [
                "",
                "## 交叉验证",
                "",
                "```text",
                format_cross_validation(cv_results),
                "```",
            ]
        )
    markdown_path = _write_text(
        os.path.join(args.output_dir, "benchmark.md"), "\n".join(markdown_lines) + "\n"
    )
    print(f"\n模型已保存到：{model_path}")
    print(f"JSON 报告：{json_path}")
    print(f"Markdown 报告：{markdown_path}")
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
            "  python run.py profile --data data/sample/train.csv "
            "--test data/sample/test.csv --near-duplicates\n"
            "  python run.py compare --train data/sample/train.csv "
            "--test data/sample/test.csv --deduplicate --drop-overlap "
            "--drop-near-overlap --cv 5\n"
            "  python run.py train --data data/sample/train.csv --model svm\n"
            "  python run.py predict --text '湖人队夺得总冠军' --explain\n"
            "  python run.py predict --input-dir docs"
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="输出详细运行日志")
    sub = parser.add_subparsers(dest="command", help="可用子命令")

    p_demo = sub.add_parser("demo", help="一键演示完整流程")
    p_demo.add_argument("--n-per-class", type=int, default=50, help="每类样本数（默认 50）")
    p_demo.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="示例数据保存目录")
    p_demo.add_argument("--output", default=DEFAULT_MODEL_PATH, help="最佳模型保存路径")
    p_demo.set_defaults(func=cmd_demo)

    p_train = sub.add_parser("train", help="从 CSV 训练模型")
    p_train.add_argument("--data", required=True, help="训练 CSV（需含 text、label 列）")
    p_train.add_argument("--model", choices=SUPPORTED_MODELS, default="nb", help="模型类型")
    p_train.add_argument(
        "--feature-mode", choices=("word", "char"), default="word", help="特征模式"
    )
    p_train.add_argument("--balanced", action="store_true", help="启用类别平衡权重")
    p_train.add_argument(
        "--deduplicate", action="store_true", help="训练前移除完全重复文本"
    )
    p_train.add_argument("--cv", type=int, default=0, help="训练前执行 N 折交叉验证")
    p_train.add_argument("--output", default=DEFAULT_MODEL_PATH, help="模型保存路径")
    p_train.set_defaults(func=cmd_train)

    p_predict = sub.add_parser("predict", help="预测文本、CSV 或目录")
    p_predict.add_argument("--model", default=DEFAULT_MODEL_PATH, help="模型路径")
    group = p_predict.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="待分类的单条文本")
    group.add_argument("--input", help="待分类的 CSV 文件")
    group.add_argument("--input-dir", help="待分类的文本文件目录")
    p_predict.add_argument("--output", help="批量预测输出 CSV 路径")
    p_predict.add_argument(
        "--exts", default=".txt,.md", help="目录模式支持的后缀，逗号分隔"
    )
    output_mode = p_predict.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="只预览，不写入结果（默认）",
    )
    output_mode.add_argument(
        "--apply",
        dest="dry_run",
        action="store_false",
        help="确认执行预测并写入结果",
    )
    p_predict.add_argument(
        "--force",
        action="store_true",
        help="允许覆盖已存在的批量预测结果文件",
    )
    p_predict.add_argument("--explain", action="store_true", help="显示单条预测主要依据")
    p_predict.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate", help="在带标签 CSV 上评估模型")
    p_eval.add_argument("--model", default=DEFAULT_MODEL_PATH, help="模型路径")
    p_eval.add_argument("--data", required=True, help="测试 CSV（需含 text、label 列）")
    p_eval.set_defaults(func=cmd_evaluate)

    p_profile = sub.add_parser("profile", help="诊断数据集质量和重复文本")
    p_profile.add_argument("--data", required=True, help="待诊断 CSV")
    p_profile.add_argument("--test", help="可选测试 CSV，用于检查训练/测试泄漏")
    p_profile.add_argument("--text-col", default="text", help="文本列名")
    p_profile.add_argument("--label-col", default="label", help="标签列名")
    p_profile.add_argument("--output", help="JSON 报告路径")
    p_profile.add_argument(
        "--near-duplicates",
        action="store_true",
        help="检测训练集和测试集之间的近重复文本",
    )
    p_profile.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.9,
        help="近重复余弦相似度阈值（默认 0.9）",
    )
    p_profile.set_defaults(func=cmd_profile)

    p_compare = sub.add_parser("compare", help="交叉验证并对比多个分类模型")
    p_compare.add_argument("--train", required=True, help="训练 CSV")
    p_compare.add_argument("--test", required=True, help="测试 CSV")
    p_compare.add_argument("--text-col", default="text", help="文本列名")
    p_compare.add_argument("--label-col", default="label", help="标签列名")
    p_compare.add_argument(
        "--feature-mode", choices=("word", "char"), default="word", help="特征模式"
    )
    p_compare.add_argument(
        "--max-features", type=int, default=5000, help="TF-IDF 最大特征数"
    )
    p_compare.add_argument("--balanced", action="store_true", help="启用类别平衡权重")
    p_compare.add_argument(
        "--deduplicate", action="store_true", help="移除训练集完全重复文本"
    )
    p_compare.add_argument(
        "--drop-overlap",
        action="store_true",
        help="从测试集移除与训练集完全重复的文本",
    )
    p_compare.add_argument(
        "--drop-near-overlap",
        action="store_true",
        help="从测试集移除与训练集近重复的文本",
    )
    p_compare.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.9,
        help="近重复余弦相似度阈值（默认 0.9）",
    )
    p_compare.add_argument("--cv", type=int, default=5, help="分层交叉验证折数")
    p_compare.add_argument(
        "--metric",
        choices=("accuracy", "macro_f1", "weighted_f1"),
        default="macro_f1",
        help="最佳模型选择指标",
    )
    p_compare.add_argument(
        "--output-dir", default=DEFAULT_REPORT_DIR, help="模型和报告输出目录"
    )
    p_compare.set_defaults(func=cmd_compare)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。"""
    _ensure_utf8_output()
    normalized_argv = list(sys.argv[1:] if argv is None else argv)
    if "--verbose" in normalized_argv:
        normalized_argv = ["--verbose"] + [
            item for item in normalized_argv if item != "--verbose"
        ]
    parser = build_parser()
    args = parser.parse_args(normalized_argv)
    _configure_logging(getattr(args, "verbose", False))
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    try:
        return args.func(args) or 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
