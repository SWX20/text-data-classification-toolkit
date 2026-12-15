# TextKit：中文文本数据自动化分类工具

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-orange)
![Tests](https://img.shields.io/badge/tests-53%20passed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

TextKit 是一个面向中文文本的端到端分类工具，覆盖数据质量诊断、文本清洗、词级/字符级 TF-IDF、多模型对比、交叉验证、错误分析、可解释输出、批量预测和模型持久化。

项目不只演示“如何训练模型”，还重点处理真实数据中常见的重复、类别不平衡和训练测试泄漏问题。

## 真实数据结果

在 CLUE TNEWS 中文新闻标题分类任务上完成可复现实验：

- 15 个类别
- 49,726 条去重训练样本
- 534 条移除跨集合重叠后的测试样本
- 最大类别不平衡比 22.01:1
- 字符级 TF-IDF + 类别平衡逻辑回归
- Accuracy 0.4757，Macro-F1 0.4779，Weighted-F1 0.4835

同一配置在未去重、未移除重叠时 Macro-F1 为 0.5065。清理后指标回落到 0.4779，量化了重复数据带来的乐观偏差。

详细实验、混淆类别和复现命令见 [真实数据基准](docs/real_data_benchmark.md)。

## 核心能力

- **数据质量诊断**：样本数、类别分布、不平衡比、空文本、完全重复、文本长度和训练/测试重叠
- **数据泄漏处理**：完全重复检测、字符级近重复检测、跨集合清理和标签冲突统计
- **文本预处理**：HTML、URL、数字、标点和全角字符清洗，jieba 分词，停用词过滤
- **双特征模式**：词级 n-gram 与字符级 n-gram，可针对短文本和未登录词切换
- **多模型对比**：MultinomialNB、LinearSVC、LogisticRegression，按 Accuracy、Macro-F1 或 Weighted-F1 选择
- **交叉验证**：分层 K 折交叉验证，输出均值、标准差和逐折指标
- **类别不平衡处理**：线性模型支持 `class_weight="balanced"`
- **可解释性**：类别高权重特征、单条预测主要依据、混淆矩阵和主要混淆类别
- **模型持久化**：模型、清洗器、分词器、停用词和特征配置一并保存
- **批处理工程化**：CSV 和目录分块预测、UTF-8/GB18030 自动识别、日志、dry-run 预览
- **报告导出**：模型文件、JSON 指标和 Markdown 基准报告一次生成
- **工程保障**：53 项测试、固定依赖版本、Python 3.12/3.13 CI

## 处理流程

```mermaid
flowchart LR
    A[原始文本] --> B[数据质量诊断]
    B --> C[去重与泄漏检查]
    C --> D[清洗与特征提取]
    D --> E[分层交叉验证]
    E --> F[多模型留出集对比]
    F --> G[错误分析与解释]
    G --> H[模型与报告持久化]
    H --> I[CLI / Python API / 批量预测]
```

## 项目结构

```text
text-classification-toolkit/
├── textkit/
│   ├── preprocessing.py       # 清洗、分词、停用词、词频统计
│   ├── dataset.py             # CSV、数据画像、去重、泄漏检查、示例数据
│   ├── models.py              # TF-IDF、三种模型、解释、评估和持久化
│   ├── pipeline.py            # 预处理流水线、模型对比和交叉验证
│   ├── batch.py               # CSV/目录批量预测、编码识别、dry-run
│   ├── cli.py                 # demo/profile/compare/train/predict/evaluate
│   └── utils.py               # 表格与报告格式化
├── scripts/
│   └── download_tnews.py      # TNEWS 下载、抽样和 CSV 转换
├── docs/
│   ├── real_data_benchmark.md # 真实数据实验与泄漏分析
│   └── interview_guide.md     # 项目讲解、设计取舍和常见追问
├── data/
│   ├── sample/                # 离线模板数据
│   └── stopwords/
├── tests/                     # 53 项自动化测试
├── .github/workflows/ci.yml
├── run.py
├── requirements.txt
└── setup.py
```

## 安装

所有 Python 依赖安装在项目独立虚拟环境中，不使用系统全局 Python：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux 或 macOS 激活虚拟环境后使用：

```bash
python -m pip install -r requirements.txt
```

### 固定依赖

项目已验证环境为 Python 3.13.2、scikit-learn 1.10.0、NumPy 2.5.5，具体版本见 `requirements.txt`。

## 快速开始

### 1. 一键演示

```powershell
.\.venv\Scripts\python.exe run.py demo
```

演示会生成离线模板数据、对比三种模型、输出特征词并保存模型。

### 2. 数据质量诊断

```powershell
.\.venv\Scripts\python.exe run.py profile `
  --data data\sample\train.csv `
  --test data\sample\test.csv `
  --output reports\profile.json `
  --near-duplicates `
  --verbose
```

输出包括类别分布、完全重复、字符级近重复、文本长度和跨集合重叠。

### 3. 交叉验证与模型对比

```powershell
.\.venv\Scripts\python.exe run.py compare `
  --train data\sample\train.csv `
  --test data\sample\test.csv `
  --deduplicate `
  --drop-overlap `
  --drop-near-overlap `
  --similarity-threshold 0.9 `
  --cv 5 `
  --metric macro_f1 `
  --output-dir reports\sample_benchmark
```

样例数据用于验证完整链路，分类结果不代表真实模型效果。

命令会生成：

- `best_model.joblib`
- `benchmark.json`
- `benchmark.md`

### 4. 训练

```powershell
.\.venv\Scripts\python.exe run.py train `
  --data data\sample\train.csv `
  --model lr `
  --feature-mode char `
  --balanced `
  --deduplicate
```

模型文件使用 joblib 格式，只能加载来源可信的文件。

### 5. 单条预测与解释

```powershell
.\.venv\Scripts\python.exe run.py predict `
  --text "湖人队赢得总冠军" `
  --explain
```

### 6. CSV 或目录批量预测

```powershell
# 默认就是预览模式，不写输出
.\.venv\Scripts\python.exe run.py predict --input-dir docs

# 确认后执行
.\.venv\Scripts\python.exe run.py predict `
  --input data\sample\test.csv `
  --output output\predictions.csv `
  --apply `
  --verbose
```

CSV 输入支持 UTF-8、UTF-8 BOM 和 GB18030。批量处理会保留原始列，并追加 `prediction` 和 `confidence`。目标文件已存在时必须显式添加 `--force` 才会覆盖。

## 复现真实数据基准

真实数据不随仓库分发。先下载并生成 CSV：

```powershell
.\.venv\Scripts\python.exe scripts\download_tnews.py `
  --full-train `
  --output-dir data\tnews_full `
  --dry-run

.\.venv\Scripts\python.exe scripts\download_tnews.py `
  --full-train `
  --output-dir data\tnews_full `
  --apply
```

再运行最终实验：

```powershell
.\.venv\Scripts\python.exe run.py compare `
  --train data\tnews_full\train.csv `
  --test data\tnews_full\test.csv `
  --feature-mode char `
  --max-features 20000 `
  --balanced `
  --deduplicate `
  --drop-overlap `
  --cv 0 `
  --metric macro_f1 `
  --output-dir reports\tnews_clean_benchmark
```

## Python API

```python
from textkit import (
    TextClassificationPipeline,
    analyze_text_overlap,
    load_csv,
    profile_dataset,
)

train_texts, train_labels = load_csv("data/sample/train.csv")
test_texts, test_labels = load_csv("data/sample/test.csv")

print(profile_dataset(train_texts, train_labels))
print(analyze_text_overlap(train_texts, test_texts))

pipeline = TextClassificationPipeline(
    analyzer="char",
    max_features=20000,
    class_weight="balanced",
)
cv_results = pipeline.cross_validate(train_texts, train_labels, cv=5)
results = pipeline.compare_models(
    train_texts,
    train_labels,
    test_texts,
    test_labels,
    selection_metric="macro_f1",
)

print(cv_results)
print(pipeline.best_model_type)
print(pipeline.predict(["华为发布新一代人工智能芯片"]))
print(pipeline.explain_predictions(["华为发布新一代人工智能芯片"]))
```

## 测试与 CI

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

当前结果：

```text
53 passed
```

CI 执行：

- Ruff 静态检查
- Python 3.12、3.13 单元测试
- 数据质量诊断
- 示例数据交叉验证与模型对比
- CLI demo smoke test

## 简历描述

> **中文文本数据自动化处理与分类工具（TextKit）**
> - 基于 Python、scikit-learn 和 jieba 构建中文文本分类流水线，支持词级/字符级 TF-IDF、朴素贝叶斯、线性 SVM 和逻辑回归。
> - 在 CLUE TNEWS 的 15 类任务上完成真实数据实验，通过训练集去重和测试集重叠移除发现数据泄漏，使 Macro-F1 从虚高的 0.5065 回落至可信的 0.4779。
> - 实现分层交叉验证、Macro-F1 模型选择、类别平衡、混淆矩阵、特征贡献解释、JSON/Markdown 报告和 CSV/目录批量预测。
> - 建立独立虚拟环境、固定依赖版本和 53 项测试，CI 覆盖 Python 3.12/3.13。

## 面试材料

- [真实数据基准](docs/real_data_benchmark.md)
- [90 秒项目介绍、设计取舍与常见追问](docs/interview_guide.md)

## 已知局限

- 当前近重复基于字符 TF-IDF 余弦相似度，尚未识别语义转述和复杂同源转载
- TNEWS 实验只使用新闻标题，没有融合正文和发布时间等特征
- 传统线性模型是可解释基线，不代表预训练语言模型上限
- 534 条清理后测试样本适合快速复现，不适合作为排行榜结论

## 作者

单韦熹，24 大数据 2 班

## License

[MIT](LICENSE)
