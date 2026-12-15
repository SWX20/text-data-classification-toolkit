"""textkit - 文本数据自动化处理与分类工具.

提供文本清洗、中文分词、TF-IDF 特征提取、多模型分类、批量处理与命令行接口。
"""
__version__ = "1.2.0"
__author__ = "单韦熹"

from .batch import BatchProcessor
from .dataset import (
    CATEGORIES,
    analyze_near_text_overlap,
    analyze_text_overlap,
    deduplicate_dataset,
    generate_sample_data,
    load_csv,
    profile_dataset,
    read_text_file,
    remove_near_train_test_overlap,
    remove_train_test_overlap,
    save_csv,
    split_data,
)
from .models import TextClassifier
from .pipeline import TextClassificationPipeline
from .preprocessing import (
    ChineseTokenizer,
    TextCleaner,
    load_stopwords,
    preprocess_text,
    top_keywords,
)
from .utils import (
    format_classification_report,
    format_comparison_table,
    format_cross_validation,
    format_dataset_profile,
    format_near_overlap_report,
    format_overlap_report,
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
    "analyze_text_overlap",
    "analyze_near_text_overlap",
    "deduplicate_dataset",
    "generate_sample_data",
    "load_csv",
    "profile_dataset",
    "read_text_file",
    "remove_train_test_overlap",
    "remove_near_train_test_overlap",
    "save_csv",
    "split_data",
    "BatchProcessor",
    "format_comparison_table",
    "format_classification_report",
    "format_cross_validation",
    "format_dataset_profile",
    "format_overlap_report",
    "format_near_overlap_report",
    "format_predictions",
    "pick_best",
]
