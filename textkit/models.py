"""分类模型模块.

基于 scikit-learn 的 ``Pipeline`` 将 TF-IDF 特征提取与分类器串联，支持
朴素贝叶斯、线性 SVM、逻辑回归三种模型，提供训练、预测、概率输出、
评估、特征词分析与模型持久化。
"""
import os
import tempfile
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SUPPORTED_MODELS = ("nb", "svm", "lr")

_MODEL_NAMES = {
    "nb": "MultinomialNB",
    "svm": "LinearSVC",
    "lr": "LogisticRegression",
}

SUPPORTED_ANALYZERS = ("word", "char", "char_wb")

_MODEL_FORMAT_VERSION = 1
_REQUIRED_MODEL_FIELDS = ("pipeline", "model_type", "classes")


def _atomic_joblib_dump(payload: dict, path: str) -> None:
    """原子写入 joblib 文件，失败时保留已有模型。"""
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
        joblib.dump(payload, temporary_path)
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
        raise


def _feature_names(vectorizer: TfidfVectorizer):
    """兼容不同 sklearn 版本的特征名获取方式。"""
    if hasattr(vectorizer, "get_feature_names_out"):
        return vectorizer.get_feature_names_out()
    return vectorizer.get_feature_names()  # pragma: no cover - 旧版本兼容


class TextClassifier:
    """文本分类器.

    Args:
        model_type: 模型类型，``"nb"`` / ``"svm"`` / ``"lr"``。
        max_features: TF-IDF 最大特征数。
        ngram_range: n-gram 范围。
        random_state: 随机种子。
    """

    def __init__(
        self,
        model_type: str = "nb",
        max_features: int = 5000,
        ngram_range: Optional[tuple] = None,
        random_state: int = 42,
        analyzer: str = "word",
        class_weight: Optional[str] = None,
    ) -> None:
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(
                f"不支持的模型类型 {model_type!r}，可选：{', '.join(SUPPORTED_MODELS)}"
            )
        if analyzer not in SUPPORTED_ANALYZERS:
            raise ValueError(
                f"不支持的特征模式 {analyzer!r}，可选：{', '.join(SUPPORTED_ANALYZERS)}"
            )
        self.model_type = model_type
        self.max_features = max_features
        self.analyzer = analyzer
        self.ngram_range = ngram_range or ((1, 2) if analyzer == "word" else (2, 4))
        self.random_state = random_state
        self.class_weight = class_weight
        self.classes_ = None  # type: ignore
        self.preprocessor = None  # type: ignore

        vectorizer_kwargs = {
            "max_features": max_features,
            "ngram_range": self.ngram_range,
            "sublinear_tf": True,
            "analyzer": analyzer,
        }
        if analyzer == "word":
            vectorizer_kwargs["token_pattern"] = r"(?u)\b\w+\b"
        vectorizer = TfidfVectorizer(**vectorizer_kwargs)
        estimators = {
            "nb": MultinomialNB(alpha=0.01),
            "svm": LinearSVC(
                C=1.0,
                max_iter=5000,
                random_state=random_state,
                class_weight=class_weight,
            ),
            "lr": LogisticRegression(
                alpha=0.1,
                max_iter=2000,
                random_state=random_state,
                class_weight=class_weight,
            ),
        }
        self.pipeline = Pipeline(
            [("tfidf", vectorizer), ("clf", estimators[model_type])]
        )

    # ------------------------------------------------------------------ #
    # 训练 / 预测
    # ------------------------------------------------------------------ #
    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TextClassifier":
        """训练模型并返回自身。"""
        self.pipeline.fit(list(texts), list(labels))
        self.classes_ = self.pipeline.named_steps["clf"].classes_
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """预测类别标签。"""
        return self.pipeline.predict(list(texts))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """预测类别概率（LinearSVC 不支持概率输出）。"""
        clf = self.pipeline.named_steps["clf"]
        if not hasattr(clf, "predict_proba"):
            raise NotImplementedError(
                f"{_MODEL_NAMES[self.model_type]} 不提供概率预测，请改用 predict()"
            )
        return self.pipeline.predict_proba(list(texts))

    def predict_with_confidence(self, texts: Sequence[str]) -> List[tuple]:
        """返回 ``(类别, 置信度)`` 列表；无概率输出时置信度记为 ``None``。"""
        predictions = self.predict(texts)
        try:
            proba = self.predict_proba(texts)
            confidence = proba.max(axis=1)
        except NotImplementedError:
            confidence = [None] * len(predictions)  # type: ignore
        return [
            (str(label), None if c is None else float(c))
            for label, c in zip(predictions, confidence)
        ]

    # ------------------------------------------------------------------ #
    # 评估
    # ------------------------------------------------------------------ #
    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> Dict:
        """在给定数据上评估模型，返回指标字典。"""
        predictions = self.predict(texts)
        matrix = confusion_matrix(labels, predictions, labels=list(self.classes_))
        confusions = []
        for actual_idx, actual_label in enumerate(self.classes_):
            for predicted_idx, predicted_label in enumerate(self.classes_):
                count = int(matrix[actual_idx, predicted_idx])
                if actual_idx != predicted_idx and count:
                    confusions.append(
                        {
                            "actual": str(actual_label),
                            "predicted": str(predicted_label),
                            "count": count,
                        }
                    )
        confusions.sort(key=lambda item: item["count"], reverse=True)
        return {
            "model": _MODEL_NAMES[self.model_type],
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(
                f1_score(
                    labels,
                    predictions,
                    labels=list(self.classes_),
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    labels,
                    predictions,
                    labels=list(self.classes_),
                    average="weighted",
                    zero_division=0,
                )
            ),
            "report": classification_report(
                labels,
                predictions,
                labels=list(self.classes_),
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": matrix.tolist(),
            "top_confusions": confusions[:10],
            "classes": list(self.classes_),
        }

    # ------------------------------------------------------------------ #
    # 可解释性
    # ------------------------------------------------------------------ #
    def top_features_per_class(self, top_k: int = 10) -> Dict[str, List[tuple]]:
        """返回每个类别权重最高的特征词，用于模型可解释性分析。"""
        vectorizer = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        names = _feature_names(vectorizer)
        coef = self._feature_weights(clf)
        if coef.shape[0] == 1:  # 二分类兜底
            coef = np.vstack([-coef[0], coef[0]])

        result: Dict[str, List[tuple]] = {}
        for i, cls in enumerate(self.classes_):
            row = coef[i]
            top_idx = row.argsort()[-top_k:][::-1]
            result[str(cls)] = [
                (str(names[j]), float(row[j])) for j in top_idx
            ]
        return result

    @staticmethod
    def _feature_weights(clf) -> np.ndarray:
        """提取线性模型或朴素贝叶斯的类别特征权重。"""
        if hasattr(clf, "coef_"):
            return np.asarray(clf.coef_)
        if hasattr(clf, "feature_log_prob_"):
            # 新版 sklearn 移除了 MultinomialNB.coef_，使用对数概率作为解释权重。
            return np.asarray(clf.feature_log_prob_)
        raise TypeError(f"{type(clf).__name__} 不支持特征权重分析")

    def explain_predictions(
        self, texts: Sequence[str], top_k: int = 8
    ) -> List[Dict]:
        """返回每条预测中贡献最大的特征，便于分析模型依据。"""
        vectorizer = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        names = _feature_names(vectorizer)
        matrix = vectorizer.transform(list(texts))
        class_to_index = {str(label): index for index, label in enumerate(self.classes_)}

        if hasattr(clf, "coef_"):
            weights = np.asarray(clf.coef_)
            if weights.shape[0] == 1:
                weights = np.vstack([-weights[0], weights[0]])
        elif hasattr(clf, "feature_log_prob_"):
            log_prob = np.asarray(clf.feature_log_prob_)
            weights = log_prob - log_prob.mean(axis=0, keepdims=True)
        else:
            raise TypeError(f"{type(clf).__name__} 不支持预测解释")

        predictions = self.predict(texts)
        explanations = []
        for row_index, (text, prediction) in enumerate(zip(texts, predictions)):
            class_index = class_to_index.get(str(prediction))
            if class_index is None:
                contributions = np.zeros(matrix.shape[1])
            else:
                contributions = matrix.getrow(row_index).toarray()[0] * weights[class_index]
            candidate_indices = np.flatnonzero(contributions > 0)
            if candidate_indices.size == 0:
                candidate_indices = contributions.argsort()[-top_k:]
            else:
                candidate_indices = candidate_indices[
                    contributions[candidate_indices].argsort()[-top_k:]
                ][::-1]
            explanations.append(
                {
                    "text": text,
                    "prediction": str(prediction),
                    "top_features": [
                        {
                            "feature": str(names[index]),
                            "weight": float(contributions[index]),
                        }
                        for index in candidate_indices
                    ],
                }
            )
        return explanations

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> str:
        """保存模型到磁盘，返回实际保存路径。"""
        _atomic_joblib_dump(
            {
                "format_version": _MODEL_FORMAT_VERSION,
                "pipeline": self.pipeline,
                "model_type": self.model_type,
                "classes": self.classes_,
                "max_features": self.max_features,
                "ngram_range": self.ngram_range,
                "analyzer": self.analyzer,
                "class_weight": self.class_weight,
                "random_state": self.random_state,
                "preprocessor": self.preprocessor,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str) -> "TextClassifier":
        """从磁盘加载模型.

        模型文件使用 joblib 反序列化，只应加载可信来源的文件。
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"模型文件不存在：{path}")
        try:
            data = joblib.load(path)
        except Exception as exc:
            raise ValueError(
                f"无法加载模型文件：{path}。文件可能已损坏、格式不兼容或来源不可信"
            ) from exc
        if not isinstance(data, dict):
            raise ValueError(f"模型文件格式无效：{path}，根对象必须是字典")

        missing_fields = [
            field for field in _REQUIRED_MODEL_FIELDS if field not in data
        ]
        if missing_fields:
            raise ValueError(
                f"模型文件缺少必要字段：{', '.join(missing_fields)}"
            )
        format_version = data.get("format_version", 0)
        if not isinstance(format_version, int) or format_version < 0:
            raise ValueError(f"模型文件版本字段无效：{format_version!r}")
        if format_version > _MODEL_FORMAT_VERSION:
            raise ValueError(
                f"模型文件版本 {format_version} 高于当前支持版本 "
                f"{_MODEL_FORMAT_VERSION}，请升级 textkit"
            )

        pipeline = data["pipeline"]
        if not isinstance(pipeline, Pipeline):
            raise ValueError(f"模型文件格式无效：{path}，pipeline 类型不正确")
        if not {"tfidf", "clf"}.issubset(pipeline.named_steps):
            raise ValueError(
                f"模型文件格式无效：{path}，pipeline 缺少 tfidf 或 clf 步骤"
            )
        classes = data["classes"]
        try:
            class_count = len(classes)
        except TypeError as exc:
            raise ValueError(f"模型文件格式无效：{path}，classes 不可迭代") from exc
        if class_count == 0:
            raise ValueError(f"模型文件格式无效：{path}，classes 不能为空")
        preprocessor = data.get("preprocessor")
        if preprocessor is not None and not isinstance(preprocessor, dict):
            raise ValueError(f"模型文件格式无效：{path}，preprocessor 必须是字典")

        obj = cls(
            model_type=data["model_type"],
            max_features=data.get("max_features", 5000),
            ngram_range=data.get("ngram_range"),
            random_state=data.get("random_state", 42),
            analyzer=data.get("analyzer", "word"),
            class_weight=data.get("class_weight"),
        )
        obj.pipeline = pipeline
        obj.classes_ = classes
        obj.preprocessor = preprocessor
        return obj

    def summary(self) -> str:
        """返回模型配置的简短描述。"""
        return (
            f"TextClassifier(model={_MODEL_NAMES[self.model_type]}, "
            f"analyzer={self.analyzer}, "
            f"max_features={self.max_features}, ngram_range={self.ngram_range}, "
            f"classes={list(self.classes_) if self.classes_ is not None else '未训练'})"
        )
