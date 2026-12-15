"""端到端流程模块.

把「文本清洗 -> 中文分词 -> TF-IDF -> 分类模型」串成一条可复用流水线，
并提供多模型对比能力，方便一键完成实验。
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from .models import SUPPORTED_MODELS, TextClassifier
from .preprocessing import ChineseTokenizer, TextCleaner

_PREPROCESSOR_FORMAT_VERSION = 1


class TextClassificationPipeline:
    """文本分类端到端流水线.

    Args:
        cleaner: 文本清洗器；为 None 时使用默认配置。
        tokenizer: 分词器；为 None 时使用默认配置。
        max_features: TF-IDF 最大特征数。
        ngram_range: n-gram 范围。
        random_state: 随机种子。
    """

    def __init__(
        self,
        cleaner: Optional[TextCleaner] = None,
        tokenizer: Optional[ChineseTokenizer] = None,
        max_features: int = 5000,
        ngram_range: Optional[tuple] = None,
        random_state: int = 42,
        analyzer: str = "word",
        class_weight: Optional[str] = None,
    ) -> None:
        self.cleaner = cleaner or TextCleaner()
        self.tokenizer = tokenizer or ChineseTokenizer()
        self.max_features = max_features
        self.ngram_range = ngram_range or ((1, 2) if analyzer == "word" else (2, 4))
        self.random_state = random_state
        self.analyzer = analyzer
        self.class_weight = class_weight
        self.model: Optional[TextClassifier] = None
        self.best_model_type: Optional[str] = None
        self.models: Dict[str, TextClassifier] = {}

    # ------------------------------------------------------------------ #
    def preprocess(self, texts: Sequence[str]) -> List[str]:
        """将原始文本转换为可供 TF-IDF 使用的空格分词字符串。"""
        corpus = []
        for text in texts:
            cleaned = self.cleaner.clean(text)
            if self.analyzer == "word":
                words = self.tokenizer.tokenize(cleaned)
                corpus.append(" ".join(words))
            else:
                corpus.append(cleaned)
        return corpus

    def _new_model(self, model_type: str) -> TextClassifier:
        return TextClassifier(
            model_type=model_type,
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            random_state=self.random_state,
            analyzer=self.analyzer,
            class_weight=self.class_weight,
        )

    # ------------------------------------------------------------------ #
    def fit(
        self,
        train_texts: Sequence[str],
        train_labels: Sequence[str],
        model_type: str = "nb",
    ) -> TextClassifier:
        """使用单个模型类型训练，返回训练好的分类器。"""
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(f"不支持的模型类型：{model_type}")
        corpus = self.preprocess(train_texts)
        model = self._new_model(model_type)
        model.fit(corpus, train_labels)
        self.model = model
        self.best_model_type = model_type
        self.models[model_type] = model
        return model

    def predict(self, texts: Sequence[str]) -> List[str]:
        """对原始文本进行分类，返回标签列表。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit() 或 compare_models()")
        corpus = self.preprocess(texts)
        return [str(p) for p in self.model.predict(corpus)]

    def predict_with_confidence(
        self, texts: Sequence[str]
    ) -> List[Tuple[str, Optional[float]]]:
        """返回 ``(预测类别, 置信度)`` 列表；不支持概率的模型置信度为 None。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit() 或 compare_models()")
        corpus = self.preprocess(texts)
        preds = [str(p) for p in self.model.predict(corpus)]
        proba = None
        try:
            proba = self.model.predict_proba(corpus)
        except NotImplementedError:
            pass

        results = []
        for i, pred in enumerate(preds):
            if proba is not None:
                idx = list(self.model.classes_).index(pred)
                results.append((pred, float(proba[i][idx])))
            else:
                results.append((pred, None))
        return results

    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> Dict:
        """在给定数据上评估当前模型。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit() 或 compare_models()")
        corpus = self.preprocess(texts)
        return self.model.evaluate(corpus, labels)

    def explain_predictions(self, texts: Sequence[str], top_k: int = 8) -> List[Dict]:
        """解释当前模型对原始文本的预测依据。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit() 或 compare_models()")
        return self.model.explain_predictions(self.preprocess(texts), top_k=top_k)

    # ------------------------------------------------------------------ #
    def compare_models(
        self,
        train_texts: Sequence[str],
        train_labels: Sequence[str],
        test_texts: Sequence[str],
        test_labels: Sequence[str],
        model_types: Sequence[str] = SUPPORTED_MODELS,
        selection_metric: str = "macro_f1",
    ) -> Dict[str, Dict]:
        """对比多种模型的表现，自动保留指定指标最高的模型。

        Returns:
            ``{模型类型: 评估指标字典}``，同时可通过 ``self.best_model_type``
            和 ``self.model`` 获取最佳模型。
        """
        train_corpus = self.preprocess(train_texts)
        test_corpus = self.preprocess(test_texts)

        results: Dict[str, Dict] = {}
        self.models.clear()
        for model_type in model_types:
            model = self._new_model(model_type)
            model.fit(train_corpus, train_labels)
            results[model_type] = model.evaluate(test_corpus, test_labels)
            self.models[model_type] = model

        if selection_metric not in {"accuracy", "macro_f1", "weighted_f1"}:
            raise ValueError(f"不支持的模型选择指标：{selection_metric}")
        self.best_model_type = max(results, key=lambda k: results[k][selection_metric])
        self.model = self.models[self.best_model_type]
        return results

    def cross_validate(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        model_types: Sequence[str] = SUPPORTED_MODELS,
        cv: int = 5,
    ) -> Dict[str, Dict]:
        """在训练集上执行分层交叉验证，降低单次划分造成的偶然性。"""
        if cv < 2:
            raise ValueError("交叉验证折数 cv 必须至少为 2")
        labels_array = np.asarray(list(labels))
        if len(texts) != len(labels_array):
            raise ValueError("文本数量与标签数量不一致")
        classes, counts = np.unique(labels_array, return_counts=True)
        if len(classes) < 2:
            raise ValueError("交叉验证至少需要两个类别")
        if int(counts.min()) < cv:
            raise ValueError(
                f"最小类别只有 {int(counts.min())} 条样本，无法执行 {cv} 折分层交叉验证"
            )

        corpus = self.preprocess(texts)
        splitter = StratifiedKFold(
            n_splits=cv, shuffle=True, random_state=self.random_state
        )
        folds = list(splitter.split(corpus, labels_array))
        results: Dict[str, Dict] = {}
        for model_type in model_types:
            if model_type not in SUPPORTED_MODELS:
                raise ValueError(f"不支持的模型类型：{model_type}")
            accuracy_scores = []
            macro_f1_scores = []
            for train_indices, valid_indices in folds:
                model = self._new_model(model_type)
                train_corpus = [corpus[index] for index in train_indices]
                valid_corpus = [corpus[index] for index in valid_indices]
                train_labels = labels_array[train_indices]
                valid_labels = labels_array[valid_indices]
                model.fit(train_corpus, train_labels)
                predictions = model.predict(valid_corpus)
                accuracy_scores.append(float(accuracy_score(valid_labels, predictions)))
                macro_f1_scores.append(
                    float(
                        f1_score(
                            valid_labels,
                            predictions,
                            labels=list(classes),
                            average="macro",
                            zero_division=0,
                        )
                    )
                )
            results[model_type] = {
                "cv": cv,
                "accuracy_mean": float(np.mean(accuracy_scores)),
                "accuracy_std": float(np.std(accuracy_scores)),
                "macro_f1_mean": float(np.mean(macro_f1_scores)),
                "macro_f1_std": float(np.std(macro_f1_scores)),
                "fold_accuracy": accuracy_scores,
                "fold_macro_f1": macro_f1_scores,
            }
        return results

    def save_model(self, path: str) -> str:
        """将当前最佳模型持久化到磁盘。"""
        if self.model is None:
            raise RuntimeError("没有可保存的模型")
        self.model.preprocessor = {
            "format_version": _PREPROCESSOR_FORMAT_VERSION,
            "cleaner": self.cleaner.to_config(),
            "tokenizer": self.tokenizer.to_config(),
        }
        return self.model.save(path)

    @classmethod
    def load_model(cls, path: str) -> TextClassifier:
        """从磁盘加载模型（返回分类器，需自行配合相同预处理器使用）。"""
        return TextClassifier.load(path)

    @classmethod
    def load_pipeline(cls, path: str) -> "TextClassificationPipeline":
        """从磁盘加载模型及其预处理配置。"""
        model = TextClassifier.load(path)
        preprocessor = model.preprocessor or {}
        if preprocessor:
            version = preprocessor.get("format_version", 0)
            if not isinstance(version, int) or version < 0:
                raise ValueError("模型文件中的预处理器版本无效")
            if version > _PREPROCESSOR_FORMAT_VERSION:
                raise ValueError(
                    f"模型预处理器版本 {version} 高于当前支持版本 "
                    f"{_PREPROCESSOR_FORMAT_VERSION}"
                )
            cleaner = TextCleaner.from_config(preprocessor.get("cleaner", {}))
            tokenizer = ChineseTokenizer.from_config(
                preprocessor.get("tokenizer", {})
            )
        else:
            cleaner = TextCleaner()
            tokenizer = ChineseTokenizer()

        pipeline = cls(
            cleaner=cleaner,
            tokenizer=tokenizer,
            max_features=model.max_features,
            ngram_range=model.ngram_range,
            random_state=model.random_state,
            analyzer=model.analyzer,
            class_weight=model.class_weight,
        )
        pipeline.model = model
        pipeline.best_model_type = model.model_type
        pipeline.models[model.model_type] = model
        return pipeline
