"""批量处理模块.

支持对 CSV 文件、目录文本文件进行批量分类，并在保留原始列的同时写入
预测结果与置信度。
"""
import csv
import os
from typing import List, Optional, Sequence, Tuple

from .pipeline import TextClassificationPipeline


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
    ) -> str:
        """对 CSV 批量分类，保留原有列并追加 ``prediction`` / ``confidence`` 两列。"""
        with open(input_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if text_col not in fieldnames:
            raise ValueError(f"CSV 中未找到文本列 {text_col!r}，现有列：{fieldnames}")

        texts = [row[text_col] for row in rows]
        results = self.predict_texts(texts)

        for col in ("prediction", "confidence"):
            if col not in fieldnames:
                fieldnames.append(col)

        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row, (label, confidence) in zip(rows, results):
                row = dict(row)
                row["prediction"] = label
                row["confidence"] = "" if confidence is None else f"{confidence:.4f}"
                writer.writerow(row)
        return output_path

    def predict_directory(
        self,
        input_dir: str,
        output_csv: str,
        exts: Sequence[str] = (".txt", ".md"),
    ) -> str:
        """遍历目录中的文本文件并批量分类，结果写入 CSV。"""
        paths: List[str] = []
        for root, _, filenames in os.walk(input_dir):
            for name in filenames:
                if name.lower().endswith(tuple(exts)):
                    paths.append(os.path.join(root, name))
        paths.sort()

        texts = []
        for path in paths:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
        results = self.predict_texts(texts)

        parent = os.path.dirname(os.path.abspath(output_csv))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["file", "text_preview", "prediction", "confidence"]
            )
            writer.writeheader()
            for path, text, (label, confidence) in zip(paths, texts, results):
                preview = text[:120].replace("\n", " ")
                writer.writerow(
                    {
                        "file": os.path.relpath(path, input_dir),
                        "text_preview": preview,
                        "prediction": label,
                        "confidence": "" if confidence is None else f"{confidence:.4f}",
                    }
                )
        return output_csv
