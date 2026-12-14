"""预处理模块单元测试."""
import pytest

from textkit.preprocessing import (
    ChineseTokenizer,
    TextCleaner,
    load_stopwords,
    preprocess_text,
    to_halfwidth,
    top_keywords,
)


class TestTextCleaner:
    def test_remove_html(self):
        cleaner = TextCleaner()
        assert cleaner.clean("<p>Hello 世界</p>") == "hello 世界"

    def test_remove_url_and_number(self):
        result = TextCleaner().clean("访问 https://example.com 查看 123 个结果")
        assert "https" not in result and "123" not in result

    def test_keep_numbers_when_disabled(self):
        assert "123" in TextCleaner(remove_numbers=False).clean("版本 123")

    def test_halfwidth_conversion(self):
        assert to_halfwidth("ＡＢＣ１２３") == "ABC123"

    def test_batch(self):
        results = TextCleaner().clean_batch(["<b>A</b>", "B  B"])
        assert results == ["a", "b b"]


class TestChineseTokenizer:
    def test_tokenize_returns_words(self):
        words = ChineseTokenizer(min_word_len=1).tokenize("自然语言处理很有意思")
        assert isinstance(words, list) and all(isinstance(w, str) for w in words)

    def test_filter_stopwords(self):
        tokenizer = ChineseTokenizer(stopwords={"美丽"}, min_word_len=1)
        assert "美丽" not in tokenizer.tokenize("美丽 的 花朵")

    def test_preprocess_text_string(self):
        result = preprocess_text("<p>人工智能改变世界</p>", return_string=True)
        assert isinstance(result, str) and len(result) > 0


class TestStopwords:
    def test_default_contains_common_words(self):
        assert "的" in load_stopwords()

    def test_load_from_file(self, tmp_path):
        path = tmp_path / "stopwords.txt"
        path.write_text("自定义词\n# 注释\n", encoding="utf-8")
        words = load_stopwords(str(path))
        assert "自定义词" in words and "的" in words


class TestTopKeywords:
    def test_counts_frequency(self):
        corpus = [["苹果", "手机"], ["苹果", "水果"]]
        result = top_keywords(corpus, top_k=1)
        assert result[0] == ("苹果", 2)
