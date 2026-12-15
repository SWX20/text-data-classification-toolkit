"""数据集模块.

提供中文示例数据的生成、CSV 数据的读写以及带分层采样的数据集划分。
示例数据覆盖体育、科技、财经、娱乐四类，文本由模板组合生成，便于演示全流程。
"""
import codecs
import csv
import io
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split as _sk_train_test_split
from sklearn.neighbors import NearestNeighbors

CATEGORIES = ["体育", "科技", "财经", "娱乐"]
SUPPORTED_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")

# 每个类别的文本模板，占位符由下方词库填充
_TEMPLATES = {
    "体育": [
        "在{赛事}中，{球队}以{比分}战胜对手，{球员}打进关键一球，现场球迷欢呼雀跃。",
        "{球队}宣布签下新援{球员}，球迷对{赛季}的联赛表现充满期待。",
        "{教练}带领{球队}夺得{赛事}冠军，这是俱乐部历史上第一次捧起奖杯。",
        "{球员}在{赛事}中受伤，将缺席接下来一个月的比赛和训练。",
        "本赛季{联赛}竞争激烈，{球队}凭借稳定的防守暂时位居积分榜首。",
    ],
    "科技": [
        "{公司}发布新一代{产品}，采用先进的{技术}，整体性能大幅提升。",
        "研究团队在{领域}取得突破，新{算法}在图像识别任务上表现优异。",
        "{公司}加大在{技术}领域的研发投入，计划明年推出智能{产品}。",
        "专家认为{技术}将改变{行业}，未来几年应用会更加普及。",
        "开源社区发布新的{产品}框架，开发者社区反响热烈，下载量迅速增长。",
    ],
    "财经": [
        "{市场}今日{走势}，{指数}收盘上涨，成交量较前一交易日明显放大。",
        "央行宣布调整{利率}，分析人士认为这将影响{领域}的资金成本。",
        "{公司}发布季度财报，营收同比增长，利润超出市场预期。",
        "受{因素}影响，{市场}出现短期波动，投资者密切关注政策动向。",
        "基金经理表示，当前{市场}估值合理，建议关注{领域}的长期投资机会。",
    ],
    "娱乐": [
        "电影《{作品}》即将上映，{明星}在片中饰演主要角色，引发粉丝热议。",
        "{明星}的新专辑正式发布，主打歌曲迅速登上音乐榜单首位。",
        "热门综艺《{作品}》开播，{明星}的精彩表现成为观众讨论的焦点。",
        "{导演}的新剧顺利杀青，预计明年在视频平台播出，备受期待。",
        "颁奖典礼昨晚举行，{明星}凭借在《{作品}》中的出色表演获得大奖。",
    ],
}

# 模板填充词库
_FILLERS = {
    "赛事": ["世界杯", "决赛", "季后赛", "半决赛", "锦标赛", "亚洲杯"],
    "球队": ["皇家马德里", "湖人队", "曼联", "勇士队", "拜仁", "中国女排"],
    "球员": ["梅西", "詹姆斯", "C罗", "库里", "内马尔", "孙兴慜"],
    "比分": ["两比一", "三比零", "一比零", "四比二", "加时险胜"],
    "教练": ["主教练", "外籍教练", "新任教练", "功勋教练"],
    "赛季": ["新赛季", "本赛季", "下赛季"],
    "联赛": ["中超联赛", "英超联赛", "常规赛", "欧冠联赛"],
    "公司": ["谷歌", "微软", "华为", "苹果", "特斯拉", "阿里巴巴"],
    "产品": ["智能手机", "AI助手", "芯片", "操作系统", "云服务器"],
    "技术": ["人工智能", "深度学习", "5G通信", "量子计算", "区块链"],
    "领域": ["自然语言处理", "计算机视觉", "自动驾驶", "推荐系统", "智能制造"],
    "算法": ["神经网络", "Transformer模型", "强化学习算法"],
    "行业": ["科技行业", "制造业", "医疗行业", "教育行业"],
    "市场": ["A股市场", "港股市场", "美股市场", "债券市场"],
    "走势": ["小幅上涨", "震荡整理", "高开高走", "低位反弹"],
    "指数": ["沪指", "深成指", "创业板指", "纳斯达克指数"],
    "利率": ["基准利率", "存款利率", "贷款利率"],
    "因素": ["政策调整", "国际经济形势", "资金流动", "季节因素"],
    "作品": ["长安三万里", "流浪地球", "繁花", "狂飙", "奥运时刻"],
    "明星": ["周杰伦", "杨紫", "成毅", "泰勒斯威夫特", "邓紫棋"],
    "导演": ["张艺谋", "诺兰", "陈凯歌", "郭帆"],
}


def generate_sample_data(n_per_class: int = 50, seed: int = 42) -> Tuple[List[str], List[str]]:
    """生成均衡的中文四类文本示例数据.

    Args:
        n_per_class: 每个类别生成的样本数，默认 50。
        seed: 随机种子，保证结果可复现。

    Returns:
        ``(texts, labels)`` 二元组，已整体打乱顺序。
    """
    if n_per_class <= 0:
        raise ValueError("每类样本数必须大于 0")

    rng = random.Random(seed)
    texts: List[str] = []
    labels: List[str] = []
    seen_texts: set[str] = set()
    for category in CATEGORIES:
        templates = _TEMPLATES[category]
        category_count = 0
        attempts = 0
        max_attempts = max(n_per_class * 200, 1000)
        while category_count < n_per_class:
            attempts += 1
            if attempts > max_attempts:
                raise ValueError(
                    f"类别 {category} 的模板组合不足以生成 {n_per_class} 条唯一文本，"
                    "请减少每类样本数或扩充模板词库"
                )
            template = rng.choice(templates)
            filled = template
            for field in re.findall(r"\{([^}]+)\}", template):
                choices = _FILLERS.get(field, [field])
                filled = filled.replace("{" + field + "}", rng.choice(choices), 1)
            if filled in seen_texts:
                continue
            seen_texts.add(filled)
            texts.append(filled)
            labels.append(category)
            category_count += 1

    combined = list(zip(texts, labels))
    rng.shuffle(combined)
    texts, labels = zip(*combined)  # type: ignore
    return list(texts), list(labels)


def save_csv(
    path: str,
    texts: List[str],
    labels: Optional[List[str]] = None,
    predictions: Optional[List[str]] = None,
    text_col: str = "text",
) -> None:
    """将文本及可选标签/预测结果写入 CSV（UTF-8 with BOM，Excel 友好）。"""
    if labels is not None and len(labels) != len(texts):
        raise ValueError("标签数量与文本数量不一致")
    if predictions is not None and len(predictions) != len(texts):
        raise ValueError("预测结果数量与文本数量不一致")
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [text_col]
    if labels is not None:
        fieldnames.append("label")
    if predictions is not None:
        fieldnames.append("prediction")

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for i, text in enumerate(texts):
            row = {text_col: text}
            if labels is not None:
                row["label"] = labels[i]
            if predictions is not None:
                row["prediction"] = predictions[i]
            writer.writerow(row)


def detect_text_file_encoding(
    path: str, encodings: Tuple[str, ...] = SUPPORTED_ENCODINGS
) -> str:
    """流式检测文本文件编码，避免一次性载入整个文件。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")
    for encoding in encodings:
        decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
        try:
            with open(file_path, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    decoder.decode(chunk)
                decoder.decode(b"", final=True)
            return encoding
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法识别文件编码：{path}，已尝试 {', '.join(encodings)}")


def read_text_file(
    path: str, encodings: Tuple[str, ...] = SUPPORTED_ENCODINGS
) -> Tuple[str, str]:
    """读取文本文件，依次尝试 UTF-8 和 GB18030 编码。"""
    encoding = detect_text_file_encoding(path, encodings=encodings)
    return Path(path).read_text(encoding=encoding), encoding


def _read_csv_rows(
    path: str, text_col: str, label_col: str
) -> Tuple[List[dict], List[str], str]:
    content, encoding = read_text_file(path)
    reader = csv.DictReader(io.StringIO(content))
    fieldnames = list(reader.fieldnames or [])
    if text_col not in fieldnames:
        raise ValueError(f"CSV 中未找到文本列 {text_col!r}，现有列：{fieldnames}")
    rows = list(reader)
    if not rows:
        raise ValueError(f"CSV 中没有可处理的数据行：{path}")
    return rows, fieldnames, encoding


def load_csv(
    path: str,
    text_col: str = "text",
    label_col: str = "label",
) -> Tuple[List[str], Optional[List[str]]]:
    """从 CSV 读取文本与标签.

    Returns:
        ``(texts, labels)``；若不存在标签列则 ``labels`` 为 ``None``。
    """
    rows, fieldnames, _ = _read_csv_rows(path, text_col=text_col, label_col=label_col)
    texts: List[str] = []
    labels: List[str] = []
    has_label = label_col in fieldnames
    for row in rows:
        text = row.get(text_col, "")
        if text is None or not text.strip():
            raise ValueError(f"CSV 中存在空文本行：{path}")
        texts.append(text)
        if has_label:
            label = row.get(label_col, "")
            if label is None or not label.strip():
                raise ValueError(f"CSV 中存在空标签行：{path}")
            labels.append(label)
    return texts, labels if has_label else None


def profile_dataset(
    texts: List[str], labels: Optional[List[str]] = None
) -> dict:
    """统计数据规模、类别分布、重复文本和长度特征。"""
    if not texts:
        raise ValueError("数据集不能为空")
    if labels is not None and len(labels) != len(texts):
        raise ValueError("标签数量与文本数量不一致")

    normalized = [text.strip().lower() for text in texts]
    text_counts = Counter(normalized)
    duplicate_count = sum(count - 1 for count in text_counts.values() if count > 1)
    lengths = [len(text) for text in texts]
    profile = {
        "sample_count": len(texts),
        "class_count": len(set(labels)) if labels is not None else None,
        "empty_text_count": sum(not text.strip() for text in texts),
        "duplicate_count": duplicate_count,
        "duplicate_ratio": duplicate_count / len(texts),
        "avg_char_length": sum(lengths) / len(lengths),
        "min_char_length": min(lengths),
        "max_char_length": max(lengths),
    }
    if labels is not None:
        distribution = Counter(labels)
        counts = list(distribution.values())
        profile.update(
            {
                "class_distribution": dict(
                    sorted(distribution.items(), key=lambda item: (-item[1], item[0]))
                ),
                "min_class_count": min(counts),
                "max_class_count": max(counts),
                "imbalance_ratio": max(counts) / min(counts),
            }
        )
    return profile


def _normalize_text(text: str) -> str:
    """生成用于完全重复判断的规范化文本。"""
    return text.strip().lower()


def analyze_text_overlap(train_texts: List[str], test_texts: List[str]) -> dict:
    """检查训练集与测试集之间的完全重复文本，避免数据泄漏.

    ``overlap_count`` 和测试集重叠比例按实际样本行计算，与
    :func:`remove_train_test_overlap` 的删除数量保持一致。唯一文本口径
    通过 ``unique_*`` 字段单独提供。
    """
    normalized_train = [_normalize_text(text) for text in train_texts]
    normalized_test = [_normalize_text(text) for text in test_texts]
    normalized_train = [text for text in normalized_train if text]
    normalized_test = [text for text in normalized_test if text]
    train_set = set(normalized_train)
    test_set = set(normalized_test)
    overlap = train_set & test_set
    train_overlap_count = sum(text in test_set for text in normalized_train)
    test_overlap_count = sum(text in train_set for text in normalized_test)
    return {
        "overlap_count": test_overlap_count,
        "train_overlap_count": train_overlap_count,
        "test_overlap_count": test_overlap_count,
        "unique_overlap_count": len(overlap),
        "train_sample_count": len(normalized_train),
        "test_sample_count": len(normalized_test),
        "train_unique_count": len(train_set),
        "test_unique_count": len(test_set),
        "train_overlap_ratio": (
            train_overlap_count / len(normalized_train) if normalized_train else 0.0
        ),
        "test_overlap_ratio": (
            test_overlap_count / len(normalized_test) if normalized_test else 0.0
        ),
        "unique_train_overlap_ratio": (
            len(overlap) / len(train_set) if train_set else 0.0
        ),
        "unique_test_overlap_ratio": (
            len(overlap) / len(test_set) if test_set else 0.0
        ),
        "examples": sorted(overlap)[:10],
    }


def _find_near_overlap_matches(
    train_texts: List[str],
    test_texts: List[str],
    threshold: float,
    max_features: int,
) -> Tuple[List[dict], int]:
    """查找测试集文本在训练集中的最近邻。"""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("相似度阈值必须在 0 到 1 之间")
    if max_features < 1:
        raise ValueError("近重复检测最大特征数必须大于 0")

    valid_train = [
        (text, _normalize_text(text))
        for text in train_texts
        if _normalize_text(text)
    ]
    valid_test = [
        (index, text, _normalize_text(text))
        for index, text in enumerate(test_texts)
        if _normalize_text(text)
    ]
    if not valid_train or not valid_test:
        return [], len(valid_test)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        max_features=max_features,
        sublinear_tf=True,
    )
    train_matrix = vectorizer.fit_transform([text for _, text in valid_train])
    test_matrix = vectorizer.transform([text for _, _, text in valid_test])
    if train_matrix.shape[1] == 0:
        raise ValueError("训练文本没有可用于近重复检测的字符特征")

    neighbors = NearestNeighbors(
        n_neighbors=1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    neighbors.fit(train_matrix)
    distances, indices = neighbors.kneighbors(test_matrix, n_neighbors=1)

    matches = []
    for row_index, (test_index, test_text, _) in enumerate(valid_test):
        similarity = max(0.0, min(1.0, 1.0 - float(distances[row_index, 0])))
        if similarity < threshold:
            continue
        train_text = valid_train[int(indices[row_index, 0])][0]
        matches.append(
            {
                "test_index": test_index,
                "train_text": train_text,
                "test_text": test_text,
                "similarity": similarity,
            }
        )
    return matches, len(valid_test)


def _build_near_overlap_report(
    matches: List[dict],
    test_count: int,
    threshold: float,
) -> dict:
    """构造近重复检测报告。"""
    exact_count = 0
    for match in matches:
        if _normalize_text(match["train_text"]) == _normalize_text(match["test_text"]):
            exact_count += 1
    ordered = sorted(matches, key=lambda item: item["similarity"], reverse=True)
    return {
        "threshold": threshold,
        "near_overlap_count": len(matches),
        "near_overlap_ratio": len(matches) / test_count if test_count else 0.0,
        "exact_duplicate_count": exact_count,
        "near_duplicate_only_count": len(matches) - exact_count,
        "examples": [
            {
                "train_text": item["train_text"],
                "test_text": item["test_text"],
                "similarity": round(item["similarity"], 4),
            }
            for item in ordered[:10]
        ],
    }


def analyze_near_text_overlap(
    train_texts: List[str],
    test_texts: List[str],
    threshold: float = 0.9,
    max_features: int = 20000,
) -> dict:
    """检测训练集与测试集之间的字符级近重复文本。"""
    matches, test_count = _find_near_overlap_matches(
        train_texts,
        test_texts,
        threshold=threshold,
        max_features=max_features,
    )
    return _build_near_overlap_report(matches, test_count, threshold)


def remove_near_train_test_overlap(
    train_texts: List[str],
    test_texts: List[str],
    test_labels: List[str],
    threshold: float = 0.9,
    max_features: int = 20000,
) -> Tuple[List[str], List[str], dict]:
    """从测试集移除与训练集近重复的文本。"""
    if len(test_texts) != len(test_labels):
        raise ValueError("测试文本数量与标签数量不一致")
    matches, test_count = _find_near_overlap_matches(
        train_texts,
        test_texts,
        threshold=threshold,
        max_features=max_features,
    )
    removed_indices = {match["test_index"] for match in matches}
    kept_texts = []
    kept_labels = []
    for index, (text, label) in enumerate(zip(test_texts, test_labels)):
        if index in removed_indices:
            continue
        kept_texts.append(text)
        kept_labels.append(label)
    report = _build_near_overlap_report(matches, test_count, threshold)
    report["removed_count"] = len(removed_indices)
    report["removed_ratio"] = (
        len(removed_indices) / len(test_texts) if test_texts else 0.0
    )
    return kept_texts, kept_labels, report


def deduplicate_dataset(
    texts: List[str], labels: Optional[List[str]] = None
) -> Tuple[List[str], Optional[List[str]], dict]:
    """按规范化文本去重，并统计重复样本与标签冲突。"""
    if labels is not None and len(labels) != len(texts):
        raise ValueError("标签数量与文本数量不一致")
    seen = {}
    kept_texts = []
    kept_labels = [] if labels is not None else None
    duplicate_count = 0
    conflict_count = 0
    for index, text in enumerate(texts):
        key = _normalize_text(text)
        label = labels[index] if labels is not None else None
        if key in seen:
            duplicate_count += 1
            if labels is not None and seen[key] != label:
                conflict_count += 1
            continue
        seen[key] = label
        kept_texts.append(text)
        if kept_labels is not None:
            kept_labels.append(label)
    report = {
        "removed_count": duplicate_count,
        "removed_ratio": duplicate_count / len(texts) if texts else 0.0,
        "label_conflict_count": conflict_count,
    }
    return kept_texts, kept_labels, report


def remove_train_test_overlap(
    train_texts: List[str],
    test_texts: List[str],
    test_labels: List[str],
) -> Tuple[List[str], List[str], dict]:
    """从测试集移除与训练集完全重复的文本。"""
    if len(test_texts) != len(test_labels):
        raise ValueError("测试文本数量与标签数量不一致")
    train_set = {
        normalized
        for text in train_texts
        if (normalized := _normalize_text(text))
    }
    kept_texts = []
    kept_labels = []
    removed = []
    for text, label in zip(test_texts, test_labels):
        if _normalize_text(text) in train_set:
            removed.append(text)
            continue
        kept_texts.append(text)
        kept_labels.append(label)
    removed_normalized = {_normalize_text(text) for text in removed}
    report = {
        "removed_count": len(removed),
        "removed_ratio": len(removed) / len(test_texts) if test_texts else 0.0,
        "unique_removed_count": len({text for text in removed_normalized if text}),
    }
    return kept_texts, kept_labels, report


def split_data(
    texts: List[str],
    labels: List[str],
    test_size: float = 0.25,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """带分层采样的训练/测试集划分，返回 ``(train_x, test_x, train_y, test_y)``。"""
    return _sk_train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
