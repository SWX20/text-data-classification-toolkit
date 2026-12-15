"""文本预处理模块.

包含文本清洗（去 HTML / URL / 数字 / 标点）、中文分词（jieba）、停用词过滤
以及词频统计等常用功能。所有类都支持直接调用（__call__），方便串联使用。
"""
import io
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

import jieba

# --------------------------------------------------------------------------- #
# 内置默认停用词：保证在没有外部词表文件时也能正常工作
# --------------------------------------------------------------------------- #
DEFAULT_STOPWORDS: Set[str] = set(
    """
    的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 它们 这 那
    这个 那个 因为 所以 但是 如果 虽然 然后 以及 还有 就是 不是 也是 可以
    已经 可能 应该 需要 通过 进行 目前 表示 认为 这样 那样 一些 一种 一定
    一样 一般 同时 或者 等等 啊 呢 吧 吗 哦 嗯 哈 呀 被 把 让 给 对 从
    在 向 到 以 按 于 为 之 其 该 此 各 每 并 且 又 再 更 很 最 太 也
    """.split()
)

# 预编译正则表达式
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s]+", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

# 全角 -> 半角字符映射表
_FULLWIDTH_MAP = {ord(ch): ord(ch) - 0xFEE0 for ch in
                  "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～"}
# 全角数字 ０-９、大写字母 Ａ-Ｚ、小写字母 ａ-ｚ
for _code in (
    list(range(0xFF10, 0xFF1A))
    + list(range(0xFF21, 0xFF3B))
    + list(range(0xFF41, 0xFF5B))
):
    _FULLWIDTH_MAP[_code] = _code - 0xFEE0
_FULLWIDTH_MAP[0x3000] = 0x20  # 全角空格


def load_stopwords(path: Optional[str] = None) -> Set[str]:
    """加载停用词表.

    Args:
        path: 停用词文件路径（每行一个词）。为 ``None`` 时仅返回内置默认停用词。

    Returns:
        停用词集合（内置默认词始终包含在内）。
    """
    words = set(DEFAULT_STOPWORDS)
    if path:
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                word = line.strip()
                if word and not word.startswith("#"):
                    words.add(word)
    return words


def to_halfwidth(text: str) -> str:
    """将全角字符转换为半角字符。"""
    return text.translate(_FULLWIDTH_MAP)


class TextCleaner:
    """文本清洗器.

    依次执行：全角转半角 -> 去 HTML 标签 -> 去 URL -> 去数字 -> 去标点 -> 规范空白。

    Args:
        remove_numbers: 是否移除数字，默认 True。
        remove_punct: 是否移除标点符号，默认 True。
        lowercase: 是否将英文转为小写，默认 True。
    """

    def __init__(
        self,
        remove_numbers: bool = True,
        remove_punct: bool = True,
        lowercase: bool = True,
    ) -> None:
        self.remove_numbers = remove_numbers
        self.remove_punct = remove_punct
        self.lowercase = lowercase

    def clean(self, text: str) -> str:
        """清洗单条文本并返回结果。"""
        if not isinstance(text, str):
            text = str(text)
        text = to_halfwidth(text)
        text = _HTML_TAG_RE.sub(" ", text)
        text = _URL_RE.sub(" ", text)
        if self.remove_numbers:
            text = _NUMBER_RE.sub(" ", text)
        if self.remove_punct:
            text = _PUNCT_RE.sub(" ", text)
        if self.lowercase:
            text = text.lower()
        return _SPACE_RE.sub(" ", text).strip()

    def clean_batch(self, texts: Iterable[str]) -> List[str]:
        """批量清洗文本。"""
        return [self.clean(t) for t in texts]

    def __call__(self, text: str) -> str:
        return self.clean(text)

    def to_config(self) -> dict:
        """导出可持久化的清洗配置。"""
        return {
            "remove_numbers": self.remove_numbers,
            "remove_punct": self.remove_punct,
            "lowercase": self.lowercase,
        }

    @classmethod
    def from_config(cls, config: dict) -> "TextCleaner":
        """从持久化配置恢复清洗器。"""
        if not isinstance(config, dict):
            raise ValueError("清洗器配置格式无效")
        options = {
            "remove_numbers": config.get("remove_numbers", True),
            "remove_punct": config.get("remove_punct", True),
            "lowercase": config.get("lowercase", True),
        }
        if not all(isinstance(value, bool) for value in options.values()):
            raise ValueError("清洗器配置中的开关必须是布尔值")
        return cls(**options)


class ChineseTokenizer:
    """中文分词器（基于 jieba）.

    Args:
        stopwords: 停用词集合；为 ``None`` 且 ``use_default_stopwords`` 为 True 时
            使用内置默认停用词。
        min_word_len: 保留词的最小长度，默认 2（过滤单字词）。
        use_default_stopwords: 是否合并内置默认停用词，默认 True。
        user_dict: jieba 自定义词典路径。
    """

    def __init__(
        self,
        stopwords: Optional[Iterable[str]] = None,
        min_word_len: int = 2,
        use_default_stopwords: bool = True,
        user_dict: Optional[str] = None,
        user_dict_entries: Optional[Iterable[str]] = None,
    ) -> None:
        base = set(DEFAULT_STOPWORDS) if use_default_stopwords else set()
        if stopwords is not None:
            base |= set(stopwords)
        self.stopwords: Set[str] = base
        self.min_word_len = min_word_len
        self.user_dict = user_dict
        if user_dict_entries is None and user_dict:
            user_dict_entries = self._read_user_dict(user_dict)
        raw_entries = list(user_dict_entries or [])
        if not all(isinstance(line, str) for line in raw_entries):
            raise ValueError("自定义词典内容必须全部是字符串")
        self.user_dict_entries = [
            line.strip()
            for line in raw_entries
            if line.strip() and not line.strip().startswith("#")
        ]
        if self.user_dict_entries:
            jieba.load_userdict(io.StringIO("\n".join(self.user_dict_entries)))

    @staticmethod
    def _read_user_dict(path: str) -> List[str]:
        """读取 UTF-8 自定义词典内容。"""
        try:
            content = Path(path).read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"自定义词典必须使用 UTF-8 编码：{path}") from exc
        return content.splitlines()

    def tokenize(self, text: str) -> List[str]:
        """对单条文本分词，返回过滤后的词列表。"""
        words = jieba.lcut(text)
        return [
            w for w in words
            if w.strip()
            and w not in self.stopwords
            and len(w) >= self.min_word_len
            and not w.isspace()
        ]

    def tokenize_batch(self, texts: Iterable[str]) -> List[List[str]]:
        """批量分词。"""
        return [self.tokenize(t) for t in texts]

    def __call__(self, text: str) -> List[str]:
        return self.tokenize(text)

    def to_config(self) -> dict:
        """导出可持久化的分词配置。"""
        return {
            "stopwords": sorted(self.stopwords),
            "min_word_len": self.min_word_len,
            "user_dict": self.user_dict,
            "user_dict_entries": self.user_dict_entries,
        }

    @classmethod
    def from_config(cls, config: dict) -> "ChineseTokenizer":
        """从持久化配置恢复分词器。"""
        if not isinstance(config, dict):
            raise ValueError("分词器配置格式无效")
        stopwords = config.get("stopwords", [])
        if not isinstance(stopwords, (list, tuple, set)):
            raise ValueError("分词器停用词配置必须是列表")
        min_word_len = config.get("min_word_len", 2)
        if not isinstance(min_word_len, int) or min_word_len < 1:
            raise ValueError("分词器最小词长必须是正整数")
        user_dict = config.get("user_dict")
        if user_dict is not None and not isinstance(user_dict, str):
            raise ValueError("分词器自定义词典路径必须是字符串")
        user_dict_entries = config.get("user_dict_entries", [])
        if not isinstance(user_dict_entries, (list, tuple)):
            raise ValueError("分词器自定义词典内容必须是列表")
        if not all(isinstance(line, str) for line in user_dict_entries):
            raise ValueError("分词器自定义词典内容必须全部是字符串")
        return cls(
            stopwords=stopwords,
            min_word_len=min_word_len,
            use_default_stopwords=False,
            user_dict=user_dict,
            user_dict_entries=user_dict_entries,
        )


def preprocess_text(
    text: str,
    cleaner: Optional[TextCleaner] = None,
    tokenizer: Optional[ChineseTokenizer] = None,
    return_string: bool = False,
):
    """端到端预处理：清洗 -> 分词.

    Args:
        text: 原始文本。
        cleaner: 文本清洗器，为 None 时使用默认配置。
        tokenizer: 分词器，为 None 时使用默认配置。
        return_string: 为 True 时返回以空格连接的字符串（可直接喂给 TF-IDF），
            否则返回词列表。

    Returns:
        预处理结果（词列表或空格分隔字符串）。
    """
    cleaner = cleaner or TextCleaner()
    tokenizer = tokenizer or ChineseTokenizer()
    words = tokenizer.tokenize(cleaner.clean(text))
    return " ".join(words) if return_string else words


def top_keywords(
    corpus: Sequence[str],
    top_k: int = 20,
    stopwords: Optional[Iterable[str]] = None,
) -> List[tuple]:
    """统计语料词频，返回出现次数最多的关键词.

    Args:
        corpus: 已分词的语料（词列表的序列）。
        top_k: 返回前 K 个关键词。
        stopwords: 需要额外过滤的词集合。

    Returns:
        形如 ``[(word, count), ...]`` 的列表，按词频降序排列。
    """
    extra = set(stopwords or [])
    counter: Counter = Counter()
    for words in corpus:
        counter.update(w for w in words if w not in extra)
    return counter.most_common(top_k)
