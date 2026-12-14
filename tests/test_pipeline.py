"""端到端流水线单元测试."""
import pytest

from textkit.dataset import generate_sample_data, split_data
from textkit.pipeline import TextClassificationPipeline


@pytest.fixture(scope="module")
def data():
    texts, labels = generate_sample_data(n_per_class=20)
    return split_data(texts, labels, test_size=0.3)


def test_fit_and_predict(data):
    train_x, test_x, train_y, _ = data
    pipeline = TextClassificationPipeline()
    pipeline.fit(train_x, train_y, model_type="nb")
    preds = pipeline.predict(test_x[:5])
    assert len(preds) == 5
    assert set(preds).issubset(set(train_y))


def test_compare_models(data):
    train_x, test_x, train_y, test_y = data
    pipeline = TextClassificationPipeline()
    results = pipeline.compare_models(train_x, train_y, test_x, test_y)
    assert set(results.keys()) == {"nb", "svm", "lr"}
    assert pipeline.best_model_type in results
    assert all(0.0 <= r["accuracy"] <= 1.0 for r in results.values())


def test_evaluate(data):
    train_x, test_x, train_y, test_y = data
    pipeline = TextClassificationPipeline()
    pipeline.fit(train_x, train_y)
    metrics = pipeline.evaluate(test_x, test_y)
    assert "accuracy" in metrics and "report" in metrics


def test_predict_with_confidence(data):
    train_x, test_x, train_y, _ = data
    pipeline = TextClassificationPipeline()
    pipeline.fit(train_x, train_y, model_type="nb")
    results = pipeline.predict_with_confidence(test_x[:3])
    assert len(results) == 3
    assert all(isinstance(label, str) and isinstance(conf, float) for label, conf in results)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        TextClassificationPipeline().predict(["未训练的文本"])
