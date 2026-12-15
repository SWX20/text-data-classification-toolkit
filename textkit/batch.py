"""批量处理模块.

支持对 CSV 文件、目录文本文件进行批量分类，并在保留原始列的同时写入
预测结果与置信度。
"""
import csv
import logging
import os
import tempfile
from typing import List, Optional, Sequence, Tuple

from .dataset import detect_text_file_encoding, read_text_file
from .pipeline import TextClassificationPipeline

LOGGER = logging.getLogger(__name__)


def _ensure_output_available(path: str, overwrite: bool) -> None:
    """确认输出路径可以安全写入。"""
    if os.path.exists(path) and not overwrite:
        raise ValueError(
            f"输出文件已存在：{path}。确认覆盖时请使用 --force"
        )


def _write_csv_atomic(
    path: str,
    fieldnames: Sequence[str],
    rows,
    overwrite: bool,
) -> None:
    """先写临时文件再原子替换，避免异常时损坏已有输出。"""
    _ensure_output_available(path, overwrite)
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
                f, fieldnames=fieldnames, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError as cleanup_error:
                LOGGER.warning("清理临时文件失败：%s，原因：%s", temporary_path, cleanup_error)
        raise


class BatchProcessor:
    """批量分类器.

    Args:
        pipeline: 已训练好的文本分类流水线。
    """

    def __init__(self, pipeline: TextClassificationPipeline) -> None:
        self.pipeline = pipeline

    def predict_texts(
        self, texts: Sequence[str]
    ) -> List[Tuple[str, Optional[float]]]:
        """对文本列表批量预测，返回 ``(类别, 置信度)`` 列表。"""
        return self.pipeline.predict_with_confidence(texts)

    def predict_csv(
        self,
        input_path: str,
        output_path: str,
        text_col: str = "text",
        dry_run: bool = True,
        overwrite: bool = False,
        batch_size: int = 1000,
    ) -> str:
        """对 CSV 批量分类，默认只预览，显式关闭 dry_run 后才写入。"""
        if batch_size < 1:
            raise ValueError("批量大小必须大于 0")
        input_identity = os.path.normcase(os.path.abspath(input_path))
        output_identity = os.path.normcase(os.path.abspath(output_path))
        if input_identity == output_identity:
            raise ValueError("输入 CSV 和输出 CSV 不能是同一个文件")

        encoding = detect_text_file_encoding(input_path)
        with open(input_path, "r", encoding=encoding, newline="") as input_file:
            reader = csv.DictReader(input_file)
            fieldnames = list(reader.fieldnames or [])
            if text_col not in fieldnames:
                raise ValueError(
                    f"CSV 中未找到文本列 {text_col!r}，现有列：{fieldnames}"
                )

            if dry_run:
                row_count = 0
                for line_number, row in enumerate(reader, start=2):
                    if not (row.get(text_col) or "").strip():
                        raise ValueError(f"CSV 中存在空文本行，行号：{line_number}")
                    row_count += 1
                if row_count == 0:
                    raise ValueError(f"CSV 中没有可处理的数据行：{input_path}")
                LOGGER.info(
                    "读取 CSV：%s，编码：%s，待处理 %s 行",
                    input_path,
                    encoding,
                    row_count,
                )
                existing = (
                    "，目标文件已存在，执行时需 --force"
                    if os.path.exists(output_path)
                    else ""
                )
                LOGGER.info(
                    "预览模式：不执行预测，计划写入 %s%s", output_path, existing
                )
                return output_path

            _ensure_output_available(output_path, overwrite)
            for col in ("prediction", "confidence"):
                if col not in fieldnames:
                    fieldnames.append(col)

            def output_rows():
                row_count = 0
                pending_rows = []
                for line_number, row in enumerate(reader, start=2):
                    if not (row.get(text_col) or "").strip():
                        raise ValueError(f"CSV 中存在空文本行，行号：{line_number}")
                    pending_rows.append(row)
                    row_count += 1
                    if len(pending_rows) >= batch_size:
                        yield from self._predict_csv_batch(
                            pending_rows, text_col
                        )
                        pending_rows.clear()
                if pending_rows:
                    yield from self._predict_csv_batch(pending_rows, text_col)
                if row_count == 0:
                    raise ValueError(f"CSV 中没有可处理的数据行：{input_path}")

            _write_csv_atomic(output_path, fieldnames, output_rows(), overwrite)
        LOGGER.info("读取 CSV：%s，编码：%s", input_path, encoding)
        LOGGER.info("批量预测完成：%s", output_path)
        return output_path

    def predict_directory(
        self,
        input_dir: str,
        output_csv: str,
        exts: Sequence[str] = (".txt", ".md"),
        dry_run: bool = True,
        overwrite: bool = False,
        batch_size: int = 1000,
    ) -> str:
        """遍历目录中的文本文件并批量分类，默认只预览。"""
        if batch_size < 1:
            raise ValueError("批量大小必须大于 0")
        if not os.path.isdir(input_dir):
            raise NotADirectoryError(f"目录不存在：{input_dir}")
        paths: List[str] = []
        for root, _, filenames in os.walk(input_dir):
            for name in filenames:
                if name.lower().endswith(tuple(exts)):
                    paths.append(os.path.join(root, name))
        paths.sort()

        encodings = {}
        for path in paths:
            encoding = detect_text_file_encoding(path)
            encodings[encoding] = encodings.get(encoding, 0) + 1
        LOGGER.info(
            "扫描目录：%s，匹配文件 %s 个，编码分布：%s",
            input_dir,
            len(paths),
            encodings,
        )
        if dry_run:
            existing = "，目标文件已存在，执行时需 --force" if os.path.exists(output_csv) else ""
            LOGGER.info("预览模式：不执行预测，计划写入 %s%s", output_csv, existing)
            return output_csv
        _ensure_output_available(output_csv, overwrite)
        fieldnames = ["file", "text_preview", "prediction", "confidence"]
        if not paths:
            _write_csv_atomic(output_csv, fieldnames, [], overwrite)
            LOGGER.info("目录中没有匹配文件，已写入空结果：%s", output_csv)
            return output_csv

        def output_rows():
            pending = []
            for path in paths:
                text, _ = read_text_file(path)
                pending.append((path, text))
                if len(pending) >= batch_size:
                    yield from self._predict_directory_batch(
                        pending, input_dir
                    )
                    pending.clear()
            if pending:
                yield from self._predict_directory_batch(pending, input_dir)

        _write_csv_atomic(output_csv, fieldnames, output_rows(), overwrite)
        LOGGER.info("目录批量预测完成：%s", output_csv)
        return output_csv

    def _predict_csv_batch(
        self, rows: Sequence[dict], text_col: str
    ) -> List[dict]:
        """预测一个 CSV 行批次并返回输出行。"""
        texts = [row[text_col] for row in rows]
        results = self.predict_texts(texts)
        output_rows = []
        for row, (label, confidence) in zip(rows, results):
            output_row = dict(row)
            output_row["prediction"] = label
            output_row["confidence"] = (
                "" if confidence is None else f"{confidence:.4f}"
            )
            output_rows.append(output_row)
        return output_rows

    def _predict_directory_batch(
        self, items: Sequence[Tuple[str, str]], input_dir: str
    ) -> List[dict]:
        """预测一个目录文件批次并返回输出行。"""
        results = self.predict_texts([text for _, text in items])
        output_rows = []
        for (path, text), (label, confidence) in zip(items, results):
            output_rows.append(
                {
                    "file": os.path.relpath(path, input_dir),
                    "text_preview": text[:120].replace("\n", " "),
                    "prediction": label,
                    "confidence": (
                        "" if confidence is None else f"{confidence:.4f}"
                    ),
                }
            )
        return output_rows
