"""端到端流程模块.

把「文本清洗 -> 中文分词 -> TF-IDF -> 分类模型」串成一条可复用流水线，
并提供多模型对比能力，方便一键完成实验。
"""
from typing import Dict, List, Optional, Sequence, Tuple

from .models import SUPPORTED_MODELS, TextClassifier
from .preprocessing import ChineseTokenizer, TextCleaner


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
        ngram_range: tuple = (1, 2),
        random_state: int = 42,
    ) -> None:
        self.cleaner = cleaner or TextCleaner()
        self.tokenizer = tokenizer or ChineseTokenizer()
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.random_state = random_state
        self.model: Optional[TextClassifier] = None
        self.best_model_type: Optional[str] = None
        self.models: Dict[str, TextClassifier] = {}

    # ------------------------------------------------------------------ #
    def preprocess(self, texts: Sequence[str]) -> List[str]:
        """将原始文本转换为可供 TF-IDF 使用的空格分词字符串。"""
        corpus = []
        for text in texts:
            cleaned = self.cleaner.clean(text)
            words = self.tokenizer.tokenize(cleaned)
            corpus.append(" ".join(words))
        return corpus

    def _new_model(self, model_type: str) -> TextClassifier:
        return TextClassifier(
            model_type=model_type,
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            random_state=self.random_state,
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

    # ------------------------------------------------------------------ #
    def compare_models(
        self,
        train_texts: Sequence[str],
        train_labels: Sequence[str],
        test_texts: Sequence[str],
        test_labels: Sequence[str],
        model_types: Sequence[str] = SUPPORTED_MODELS,
    ) -> Dict[str, Dict]:
        """对比多种模型的表现，自动保留准确率最高的模型。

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

        self.best_model_type = max(results, key=lambda k: results[k]["accuracy"])
        self.model = self.models[self.best_model_type]
        return results

    def save_model(self, path: str) -> str:
        """将当前最佳模型持久化到磁盘。"""
        if self.model is None:
            raise RuntimeError("没有可保存的模型")
        return self.model.save(path)

    @classmethod
    def load_model(cls, path: str) -> TextClassifier:
        """从磁盘加载模型（返回分类器，需自行配合相同预处理器使用）。"""
        return TextClassifier.load(path)
