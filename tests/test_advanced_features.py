"""交叉验证、特征解释和字符特征测试."""
from textkit.dataset import generate_sample_data
from textkit.models import TextClassifier
from textkit.pipeline import TextClassificationPipeline
from textkit.preprocessing import ChineseTokenizer, TextCleaner


def test_cross_validate_returns_mean_and_std():
    texts, labels = generate_sample_data(n_per_class=6)
    pipeline = TextClassificationPipeline()
    results = pipeline.cross_validate(texts, labels, model_types=("nb", "lr"), cv=3)
    assert set(results) == {"nb", "lr"}
    assert results["nb"]["cv"] == 3
    assert len(results["nb"]["fold_accuracy"]) == 3
    assert 0.0 <= results["nb"]["macro_f1_mean"] <= 1.0


def test_char_features_train_and_predict():
    texts, labels = generate_sample_data(n_per_class=4)
    pipeline = TextClassificationPipeline(analyzer="char", max_features=1000)
    pipeline.fit(texts, labels, model_type="lr")
    predictions = pipeline.predict(texts[:3])
    assert len(predictions) == 3
    assert pipeline.model is not None
    assert pipeline.model.analyzer == "char"


def test_predict_explanations_contain_positive_features():
    texts, labels = generate_sample_data(n_per_class=8)
    classifier = TextClassifier(model_type="nb").fit(texts, labels)
    explanations = classifier.explain_predictions(texts[:2], top_k=5)
    assert len(explanations) == 2
    assert all(item["top_features"] for item in explanations)
    assert all("feature" in feature for feature in explanations[0]["top_features"])


def test_evaluate_reports_top_confusions():
    texts, labels = generate_sample_data(n_per_class=5)
    classifier = TextClassifier(model_type="nb").fit(texts, labels)
    metrics = classifier.evaluate(texts, labels)
    assert metrics["top_confusions"] == []
    assert len(metrics["confusion_matrix"]) == len(set(labels))


def test_save_and_load_preserves_custom_preprocessors(tmp_path):
    texts, labels = generate_sample_data(n_per_class=8)
    cleaner = TextCleaner(remove_numbers=False, remove_punct=False)
    user_dict = tmp_path / "user_dict.txt"
    user_dict.write_text("人工智能芯片 100000 n\n", encoding="utf-8")
    tokenizer = ChineseTokenizer(
        stopwords={"自定义停用词"},
        min_word_len=1,
        use_default_stopwords=False,
        user_dict=str(user_dict),
    )
    pipeline = TextClassificationPipeline(cleaner=cleaner, tokenizer=tokenizer)
    pipeline.fit(texts, labels)
    path = str(tmp_path / "custom-model.joblib")
    pipeline.save_model(path)
    user_dict.unlink()

    loaded = TextClassificationPipeline.load_pipeline(path)
    assert loaded.cleaner.to_config() == cleaner.to_config()
    assert loaded.tokenizer.to_config() == tokenizer.to_config()
    assert loaded.tokenizer.user_dict_entries == ["人工智能芯片 100000 n"]
    assert loaded.preprocess(texts[:2]) == pipeline.preprocess(texts[:2])
