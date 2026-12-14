"""分类模型模块单元测试."""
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
    loaded = TextClassifier.load(path)
    assert list(loaded.predict(test_x)) == list(clf.predict(test_x))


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
