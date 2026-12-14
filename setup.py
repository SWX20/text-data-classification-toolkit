"""Package setup for text-classification-toolkit."""
from setuptools import setup, find_packages

setup(
    name="textkit",
    version="1.0.0",
    description="文本数据自动化处理与分类工具：清洗、分词、TF-IDF 特征、多模型分类、批量处理与 CLI",
    author="单韦熹",
    author_email="202408384203@example.com",
    packages=find_packages(exclude=["tests", "tests.*"]),
    install_requires=[
        "scikit-learn>=0.23.2",
        "jieba>=0.42.1",
        "numpy>=1.18.0",
    ],
    python_requires=">=3.8",
    entry_points={
        "console_scripts": [
            "textkit=textkit.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
