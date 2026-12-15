"""分类模型模块单元测试."""
import joblib
import pytest

from textkit.dataset import generate_sample_data, split_data
from textkit.models import SUPPORTED_MODELS, TextClassifier
from textkit.preprocessing import ChineseTokenizer, TextCleaner


def _to_corpus(texts):
    cleaner, tokenizer = TextCleaner(), ChineseTokenizer()
    return [" ".join(tokenizer.tokenize(cleaner.clean(t))) for t in texts]


@pytest.fixture(scope="module")
def data():
    texts, labels = generate_sample_data(n_per_class=15)
    train_x, test_x, train_y, test_y = split_data(texts, labels, test_size=0.3)
    return _to_corpus(train_x), _to_corpus(test_x), train_y, test_y


@pytest.mark.parametrize("model_type", SUPPORTED_MODELS)
def test_train_predict_evaluate(model_type, data):
    train_x, test_x, train_y, test_y = data
    clf = TextClassifier(model_type=model_type)
    clf.fit(train_x, train_y)
    preds = clf.predict(test_x)
    assert len(preds) == len(test_y)
    metrics = clf.evaluate(test_x, test_y)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert set(metrics["report"].keys()) >= set(train_y)
    assert len(metrics["confusion_matrix"]) == len(set(train_y))


def test_save_and_load(tmp_path, data):
    train_x, test_x, train_y, _ = data
    clf = TextClassifier(model_type="nb").fit(train_x, train_y)
    path = str(tmp_path / "clf.joblib")
    clf.save(path)
    payload = joblib.load(path)
    assert payload["format_version"] == 1
    loaded = TextClassifier.load(path)
    assert list(loaded.predict(test_x)) == list(clf.predict(test_x))


def test_save_failure_preserves_existing_model(tmp_path, data, monkeypatch):
    train_x, _, train_y, _ = data
    classifier = TextClassifier(model_type="nb").fit(train_x, train_y)
    path = tmp_path / "existing.joblib"
    path.write_bytes(b"old-model")

    def fail_dump(*args, **kwargs):
        raise OSError("模拟写入失败")

    monkeypatch.setattr(joblib, "dump", fail_dump)
    with pytest.raises(OSError, match="模拟写入失败"):
        classifier.save(str(path))
    assert path.read_bytes() == b"old-model"


def test_load_rejects_incomplete_model_file(tmp_path):
    path = tmp_path / "invalid.joblib"
    joblib.dump({}, path)
    with pytest.raises(ValueError, match="缺少必要字段"):
        TextClassifier.load(str(path))


def test_load_rejects_invalid_pipeline(tmp_path):
    path = tmp_path / "invalid-pipeline.joblib"
    joblib.dump(
        {
            "format_version": 1,
            "pipeline": "not-a-pipeline",
            "model_type": "nb",
            "classes": ["体育"],
        },
        path,
    )
    with pytest.raises(ValueError, match="pipeline 类型不正确"):
        TextClassifier.load(str(path))


def test_top_features(data):
    train_x, _, train_y, _ = data
    clf = TextClassifier(model_type="nb").fit(train_x, train_y)
    features = clf.top_features_per_class(top_k=5)
    assert set(features.keys()) == set(train_y)
    assert all(len(words) == 5 for words in features.values())


def test_invalid_model_type():
    with pytest.raises(ValueError):
        TextClassifier(model_type="unknown")


def test_svm_has_no_probability():
    with pytest.raises(NotImplementedError):
        TextClassifier(model_type="svm").predict_proba(["测试文本"])


def test_evaluate_includes_training_classes_missing_from_test():
    classifier = TextClassifier(model_type="nb").fit(
        ["足球比赛", "篮球联赛", "人工智能", "计算机视觉"],
        ["体育", "体育", "科技", "科技"],
    )
    metrics = classifier.evaluate(["足球比赛"], ["体育"])
    assert "科技" in metrics["report"]
    assert metrics["macro_f1"] == pytest.approx(0.5)
