"""文本数据自动化处理与分类工具安装配置。"""
import os

from setuptools import find_packages, setup

README_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")
with open(README_PATH, "r", encoding="utf-8") as f:
    LONG_DESCRIPTION = f.read()

SAMPLE_DATA_FILES = [
    os.path.join("data", "sample", "train.csv"),
    os.path.join("data", "sample", "test.csv"),
]
STOPWORD_FILES = [
    os.path.join("data", "stopwords", "stopwords_zh.txt"),
]

setup(
    name="textkit",
    version="1.2.0",
    description="文本数据自动化处理与分类工具：清洗、分词、TF-IDF 特征、多模型分类、批量处理与 CLI",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="单韦熹",
    license="MIT",
    packages=find_packages(exclude=["tests", "tests.*"]),
    install_requires=[
        "scikit-learn>=1.10,<2",
        "jieba>=0.42.1",
        "numpy>=2.0,<3",
        "joblib>=1.3,<2",
    ],
    python_requires=">=3.12",
    data_files=[
        ("data/sample", SAMPLE_DATA_FILES),
        ("data/stopwords", STOPWORD_FILES),
    ],
    entry_points={
        "console_scripts": [
            "textkit=textkit.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
