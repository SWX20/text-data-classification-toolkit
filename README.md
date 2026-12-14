# 文本数据自动化处理与分类工具（TextKit）

> 一个面向中文文本的端到端分类工具：从原始文本清洗、分词，到 TF-IDF 特征提取、多模型训练与评估，再到批量预测与命令行调用，开箱即用。

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square)
![jieba](https://img.shields.io/badge/jieba-%E4%B8%AD%E6%96%87%E5%88%86%E8%AF%8D-red?style=flat-square)
![Tests](https://img.shields.io/badge/tests-27%20passed-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

## 功能特性

- **文本预处理**：HTML / URL / 数字 / 标点清洗、全角转半角、jieba 中文分词、停用词过滤
- **特征提取**：TF-IDF 向量化，支持 1~2 gram 与 sublinear TF
- **多模型对比**：朴素贝叶斯 / 线性 SVM / 逻辑回归一键对比，自动选出最佳模型
- **可解释性**：输出各类别 TOP 特征词、混淆矩阵、精确率 / 召回率 / F1
- **批量处理**：CSV 与目录文本文件批量分类，保留原始列并追加预测结果与置信度
- **双使用方式**：命令行 4 个子命令 + Python 库 API
- **工程化规范**：27 个单元测试、GitHub Actions CI、MIT 协议、完整文档

## 处理流程

```mermaid
flowchart LR
    A[原始文本] --> B[清洗与分词]
    B --> C[TF-IDF 特征]
    C --> D[多模型训练]
    D --> E[评估与对比]
    E --> F[最佳模型持久化]
    F --> G[批量预测 / CLI / API]
```

## 效果速览

在 200 条中文四类文本（体育 / 科技 / 财经 / 娱乐，150 训练 / 50 测试）上的结果：

| 模型 | 准确率 | Macro-F1 | Weighted-F1 |
| --- | --- | --- | --- |
| 朴素贝叶斯 (NB) | 1.0000 | 1.0000 | 1.0000 |
| 线性 SVM | 1.0000 | 1.0000 | 1.0000 |
| 逻辑回归 (LR) | 1.0000 | 1.0000 | 1.0000 |

单条文本预测示例：

```
湖人队在季后赛中以大比分击败对手，詹姆斯发挥出色。  -> 体育 (0.999)
华为发布新款人工智能芯片，采用先进制程工艺。         -> 科技 (0.992)
央行下调基准利率，A股市场今日高开高走。             -> 财经 (1.000)
新电影即将上映，主演在颁奖典礼上获得最佳演员奖。      -> 娱乐 (1.000)
```

> 说明：示例数据由模板生成、关键词区分度高，因此指标接近满分；换成真实业务数据后指标会随数据质量变化。本项目的重点是**完整可复用的工程流程**。

## 项目结构

```
text-classification-toolkit/
├── textkit/                     # 核心包
│   ├── preprocessing.py         # 清洗 / 分词 / 停用词 / 词频统计
│   ├── dataset.py               # 示例数据生成 / CSV 读写 / 分层划分
│   ├── models.py                # TF-IDF + 三种分类器 / 评估 / 持久化
│   ├── pipeline.py              # 端到端流程 / 多模型对比
│   ├── batch.py                 # CSV / 目录批量预测
│   ├── cli.py                   # 命令行接口
│   └── utils.py                 # 结果格式化
├── data/
│   ├── sample/                  # 示例数据集（train.csv / test.csv，200 条）
│   └── stopwords/stopwords_zh.txt
├── tests/                       # 27 个单元测试
├── examples/demo.py             # 库调用示例
├── .github/workflows/ci.yml     # GitHub Actions CI
├── run.py                       # 命令行快捷入口
├── requirements.txt
├── setup.py
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/<your-username>/text-classification-toolkit.git
cd text-classification-toolkit
pip install -r requirements.txt
```

### 2. 一键演示

```bash
python run.py demo
```

该命令会自动生成示例数据、对比三种模型、打印评估报告与特征词，并把数据集和最佳模型保存到本地。

### 3. 命令行使用

```bash
# 训练模型（自定义 CSV，需包含 text、label 两列）
python run.py train --data data/sample/train.csv --model nb

# 单条文本预测（默认加载 models/best.joblib）
python run.py predict --text "湖人队夺得总冠军"

# CSV 批量预测（结果含 prediction / confidence 列）
python run.py predict --input data/sample/test.csv --output output/pred.csv

# 在测试集上评估模型
python run.py evaluate --data data/sample/test.csv
```

### 4. Python API 使用

```python
from textkit import TextClassificationPipeline, generate_sample_data, split_data

texts, labels = generate_sample_data()
train_x, test_x, train_y, test_y = split_data(texts, labels)

pipeline = TextClassificationPipeline()
results = pipeline.compare_models(train_x, train_y, test_x, test_y)
print(pipeline.best_model_type)

print(pipeline.predict(["华为发布新一代人工智能芯片"]))
pipeline.save_model("models/my_model.joblib")
```

更多示例见 [`examples/demo.py`](examples/demo.py)。

## 数据集说明

- 示例数据：`data/sample/train.csv`（150 条）与 `test.csv`（50 条），四类各 50 条，由模板生成、随机种子固定为 42，可完全复现。
- 自定义数据：CSV 中包含 `text`（文本）与 `label`（类别）两列即可，无需修改代码。
- 停用词：`data/stopwords/stopwords_zh.txt`，也可以通过 `load_stopwords()` 加载自定义词表。

## 运行测试

```bash
python -m pytest tests -q
# 27 passed
```

## 技术栈

Python 3.8+ · scikit-learn · jieba · numpy · pytest · joblib · GitHub Actions

## 可写进简历的项目描述

> **文本数据自动化处理与分类工具** | 独立开发
> - 基于 Python + scikit-learn 构建中文文本分类流水线，覆盖数据清洗、jieba 分词、TF-IDF 特征提取到模型训练与评估的全流程。
> - 实现朴素贝叶斯、线性 SVM、逻辑回归多模型对比与自动优选，在自建 200 条四类数据集上达到 100% 分类准确率，并输出混淆矩阵、特征词等可解释性结果。
> - 开发 CSV / 目录批量预测与命令行接口，支持模型持久化复用；编写 27 个单元测试并接入 GitHub Actions，保证多版本 Python 下持续可运行。

## 作者

单韦熹（学号 202408384203，24 大数据 2）

## License

[MIT](LICENSE)
