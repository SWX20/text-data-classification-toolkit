"""分类模型模块.

基于 scikit-learn 的 ``Pipeline`` 将 TF-IDF 特征提取与分类器串联，支持
朴素贝叶斯、线性 SVM、逻辑回归三种模型，提供训练、预测、概率输出、
评估、特征词分析与模型持久化。
"""
import os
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
        ngram_range: tuple = (1, 2),
        random_state: int = 42,
    ) -> None:
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(
                f"不支持的模型类型 {model_type!r}，可选：{', '.join(SUPPORTED_MODELS)}"
            )
        self.model_type = model_type
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.random_state = random_state
        self.classes_ = None  # type: ignore

        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
        )
        estimators = {
            "nb": MultinomialNB(alpha=0.01),
            "svm": LinearSVC(C=1.0, max_iter=2000, random_state=random_state),
            "lr": LogisticRegression(C=10.0, max_iter=1000, random_state=random_state),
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
        return {
            "model": _MODEL_NAMES[self.model_type],
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "weighted_f1": float(
                f1_score(labels, predictions, average="weighted", zero_division=0)
            ),
            "report": classification_report(
                labels, predictions, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(
                labels, predictions, labels=list(self.classes_)
            ).tolist(),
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
        coef = np.asarray(clf.coef_)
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

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> str:
        """保存模型到磁盘，返回实际保存路径。"""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "model_type": self.model_type,
                "classes": self.classes_,
                "max_features": self.max_features,
                "ngram_range": self.ngram_range,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str) -> "TextClassifier":
        """从磁盘加载模型。"""
        data = joblib.load(path)
        obj = cls(
            model_type=data["model_type"],
            max_features=data.get("max_features", 5000),
            ngram_range=data.get("ngram_range", (1, 2)),
        )
        obj.pipeline = data["pipeline"]
        obj.classes_ = data["classes"]
        return obj

    def summary(self) -> str:
        """返回模型配置的简短描述。"""
        return (
            f"TextClassifier(model={_MODEL_NAMES[self.model_type]}, "
            f"max_features={self.max_features}, ngram_range={self.ngram_range}, "
            f"classes={list(self.classes_) if self.classes_ is not None else '未训练'})"
        )
