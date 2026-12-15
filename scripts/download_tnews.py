"""下载并抽样 CLUE TNEWS 中文新闻分类数据集.

原始数据不随仓库分发，脚本只保存公开下载地址和转换结果。
"""
import argparse
import csv
import logging
import os
import random
import sys
import tempfile
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Dict, List

LOGGER = logging.getLogger("download_tnews")

REVISION = "28178267a609dd08bdc703dd6c931dfc2c2f4431"
BASE_URL = (
    "https://huggingface.co/datasets/clue/clue/resolve/"
    f"{REVISION}/tnews"
)
FILES = {
    "train": "train-00000-of-00001.parquet",
    "validation": "validation-00000-of-00001.parquet",
}
LABEL_NAMES = [
    "故事",
    "文化",
    "娱乐",
    "体育",
    "财经",
    "房产",
    "汽车",
    "教育",
    "科技",
    "军事",
    "旅游",
    "国际",
    "股票",
    "农业",
    "游戏",
]


def _label_name(value: int) -> str:
    """将 0 到 14 或原始 100 到 114 标签统一为中文类别。"""
    index = value - 100 if value >= 100 else value
    if not 0 <= index < len(LABEL_NAMES):
        raise ValueError(f"无法识别 TNEWS 标签：{value}")
    return LABEL_NAMES[index]


def download_file(url: str, target: str, force: bool = False) -> None:
    """下载单个文件，支持断点式跳过已有文件。"""
    if os.path.exists(target) and not force:
        LOGGER.info("文件已存在，跳过下载：%s", target)
        return
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    temporary_path = target + ".part"
    LOGGER.info("下载：%s", url)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            with open(temporary_path, "wb") as f:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
        os.replace(temporary_path, target)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError as cleanup_error:
                LOGGER.warning(
                    "清理临时下载文件失败：%s，原因：%s",
                    temporary_path,
                    cleanup_error,
                )
        raise RuntimeError(f"下载失败：{url}，原因：{exc}") from exc


def read_parquet(path: str) -> List[dict]:
    """读取 Parquet 并统一列名。"""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("缺少 pyarrow，请先运行 pip install -r requirements.txt") from exc

    table = pq.read_table(path)
    columns = table.column_names
    text_column = "sentence" if "sentence" in columns else "text"
    if text_column not in columns or "label" not in columns:
        raise ValueError(f"Parquet 列不符合预期：{columns}")
    records = []
    for row in table.to_pylist():
        text = (row.get(text_column) or "").strip()
        if not text:
            continue
        label_raw = int(row["label"])
        records.append(
            {
                "text": text,
                "label": _label_name(label_raw),
                "label_id": label_raw,
            }
        )
    return records


def balanced_sample(
    records: List[dict], per_class: int, seed: int
) -> List[dict]:
    """按类别分层抽样并固定随机种子。"""
    groups: Dict[str, List[dict]] = defaultdict(list)
    for record in records:
        groups[record["label"]].append(record)
    rng = random.Random(seed)
    sampled = []
    for label in LABEL_NAMES:
        group = groups.get(label, [])
        if len(group) < per_class:
            available = "，".join(
                f"{name}={len(groups.get(name, []))}" for name in LABEL_NAMES
            )
            raise ValueError(
                f"类别 {label} 只有 {len(group)} 条，无法抽取 {per_class} 条；"
                f"各类可用数量：{available}"
            )
        rng.shuffle(group)
        sampled.extend(group[:per_class])
    rng.shuffle(sampled)
    return sampled


def write_csv(path: str, records: List[dict], force: bool = False) -> None:
    """原子写入 UTF-8 with BOM 的 CSV，默认拒绝覆盖已有文件。"""
    if os.path.exists(path) and not force:
        raise ValueError(f"输出文件已存在：{path}。确认覆盖时请使用 --force")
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
        with open(temporary_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["text", "label", "label_id"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(records)
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError as cleanup_error:
                LOGGER.warning(
                    "清理临时输出文件失败：%s，原因：%s",
                    temporary_path,
                    cleanup_error,
                )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载并抽样 CLUE TNEWS 数据集")
    parser.add_argument(
        "--output-dir", default=os.path.join("data", "tnews"), help="数据输出目录"
    )
    parser.add_argument("--train-per-class", type=int, default=200)
    parser.add_argument("--test-per-class", type=int, default=40)
    parser.add_argument(
        "--full-train", action="store_true", help="训练集保留全部样本，不执行平衡抽样"
    )
    parser.add_argument("--raw-dir", help="原始 Parquet 缓存目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force",
        action="store_true",
        help="允许覆盖已有下载文件和输出 CSV",
    )
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="只预览下载计划（默认）",
    )
    output_mode.add_argument(
        "--apply",
        dest="dry_run",
        action="store_false",
        help="确认下载数据并写入 CSV",
    )
    parser.add_argument("--verbose", action="store_true", help="输出详细日志")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    raw_dir = args.raw_dir or os.path.join(args.output_dir, "raw")
    sampled_counts = {"train": args.train_per_class, "validation": args.test_per_class}
    output_names = {"train": "train.csv", "validation": "test.csv"}
    output_paths = {
        split: os.path.join(args.output_dir, filename)
        for split, filename in output_names.items()
    }

    if args.dry_run:
        print(f"数据源：{BASE_URL}")
        print(f"原始文件目录：{os.path.abspath(raw_dir)}")
        print(
            "计划抽样："
            f"train={'全部样本' if args.full_train else str(args.train_per_class) + ' 条/类'}，"
            f"test={args.test_per_class} 条/类"
        )
        for split, filename in FILES.items():
            print(f"  {split}: {BASE_URL}/{filename}")
        return 0

    existing_outputs = [
        path for path in output_paths.values() if os.path.exists(path)
    ]
    if existing_outputs and not args.force:
        raise ValueError(
            "以下输出文件已存在，确认覆盖时请使用 --force："
            + "，".join(existing_outputs)
        )
    os.makedirs(args.output_dir, exist_ok=True)
    sampled_by_split = {}
    for split, filename in FILES.items():
        raw_path = os.path.join(raw_dir, filename)
        download_file(f"{BASE_URL}/{filename}", raw_path, force=args.force)
        records = read_parquet(raw_path)
        if split == "train" and args.full_train:
            sampled = records
        else:
            sampled = balanced_sample(
                records, per_class=sampled_counts[split], seed=args.seed
            )
        sampled_by_split[split] = (sampled, len(records))

    for split, (sampled, original_count) in sampled_by_split.items():
        output_path = output_paths[split]
        write_csv(output_path, sampled, force=args.force)
        print(f"{split}: 原始 {original_count} 条，抽样 {len(sampled)} 条 -> {output_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        LOGGER.error("%s", exc)
        sys.exit(2)
