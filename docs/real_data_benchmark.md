# TNEWS 真实数据基准

本报告记录 TextKit 在 CLUE TNEWS 中文新闻标题分类任务上的可复现实验。

## 实验环境

- Python 3.13.2
- scikit-learn 1.10.0
- Windows 11
- 运行日期：2026-12-15

## 数据来源与样本

- 数据集：CLUE TNEWS
- 来源：`https://huggingface.co/datasets/clue/clue`
- 数据版本：`28178267a609dd08bdc703dd6c931dfc2c2f4431`
- 任务：15 类中文新闻标题分类
- 原始训练集：53,360 条
- 原始验证集：10,000 条
- 官方测试集不提供本地标签，因此本实验使用验证集构造平衡测试集
- 测试集：15 类各 40 条，共 600 条

数据不随仓库分发。脚本只下载公开 Parquet 文件，并生成可复现 CSV：

```powershell
python scripts/download_tnews.py --full-train --output-dir data/tnews_full --apply
```

## 数据质量处理

未处理前：

- 训练集完全重复标题：3,634 条，占 6.81%
- 训练集与测试集重复：64 种唯一标题，涉及测试集 66 行
- 按实际样本行计算，测试集重叠比例为 11.00%
- 字符级近重复检测在 0.90 阈值下命中 70 行：66 行完全重复，4 行非完全近重复
- 训练集最大类别不平衡比：23.17:1

处理策略：

- 按规范化文本移除训练集重复标题
- 从测试集移除与训练集完全重复的标题
- 可选使用字符 TF-IDF 余弦相似度检测跨集合近重复标题
- 使用 `class_weight="balanced"` 缓解类别不平衡
- 不移动、不改写原始文件，处理只在训练流程内存中完成

清理后：

- 训练集：49,726 条
- 测试集：534 条
- 训练集重复：0 条
- 训练/测试完全重叠：0 条
- 训练集类别不平衡比：22.01:1

本报告记录的模型指标使用完全重复清理，未启用额外的近重复删除。

## 最终配置

- 文本特征：清洗后的字符级 TF-IDF
- n-gram：2 到 4
- 最大特征数：20,000
- sublinear TF：开启
- 类别权重：balanced
- 候选模型：MultinomialNB、LinearSVC、LogisticRegression
- 模型选择指标：Macro-F1

## 留出集结果

| 模型 | Accuracy | Macro-F1 | Weighted-F1 |
| --- | ---: | ---: | ---: |
| 逻辑回归 | 0.4757 | **0.4779** | 0.4835 |
| 线性 SVM | 0.4682 | 0.4685 | 0.4746 |
| 朴素贝叶斯 | 0.4569 | 0.4461 | 0.4517 |

最终选择逻辑回归，因为它取得最高 Macro-F1，同时可以输出预测置信度。

主要混淆：

| 真实类别 | 预测类别 | 数量 |
| --- | --- | ---: |
| 股票 | 财经 | 15 |
| 国际 | 军事 | 12 |
| 军事 | 国际 | 6 |
| 农业 | 财经 | 6 |
| 故事 | 娱乐 | 6 |

## 数据泄漏影响

同一配置在未去重、未移除跨集合重叠时，Macro-F1 为 0.5065；清理后回落到 0.4779。

该结果说明完全重复文本会让离线指标高估约 2.86 个百分点。项目在基准报告中主动保留这一前后对比，而不是只展示更高指标。

## 复现命令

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

完整指标、混淆矩阵和模型文件会写入 `reports/tnews_clean_benchmark/`。

## 局限

- 近重复检测基于字符相似度，无法识别语义一致的改写标题
- 任务只使用新闻标题，正文信息没有利用
- 传统线性模型适合作为可解释基线，不能代表当前预训练模型上限
- 534 条测试样本适合快速复现，但不足以生成高置信度排行榜结论
