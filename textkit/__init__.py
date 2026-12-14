"""textkit - 文本数据自动化处理与分类工具.

提供文本清洗、中文分词、TF-IDF 特征提取、多模型分类、批量处理与命令行接口。
"""
__version__ = "1.0.0"
__author__ = "单韦熹"

from .preprocessing import (
    TextCleaner,
    ChineseTokenizer,
    preprocess_text,
    load_stopwords,
    top_keywords,
)
from .models import TextClassifier
from .pipeline import TextClassificationPipeline
from .dataset import (
    CATEGORIES,
    generate_sample_data,
    load_csv,
    save_csv,
    split_data,
)
from .batch import BatchProcessor
from .utils import (
    format_comparison_table,
    format_classification_report,
    format_predictions,
    pick_best,
)

__all__ = [
    "TextCleaner",
    "ChineseTokenizer",
    "preprocess_text",
    "load_stopwords",
    "top_keywords",
    "TextClassifier",
    "TextClassificationPipeline",
    "CATEGORIES",
    "generate_sample_data",
    "load_csv",
    "save_csv",
    "split_data",
    "BatchProcessor",
    "format_comparison_table",
    "format_classification_report",
    "format_predictions",
    "pick_best",
]
