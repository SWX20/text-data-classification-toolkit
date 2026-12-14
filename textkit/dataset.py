"""数据集模块.

提供中文示例数据的生成、CSV 数据的读写以及带分层采样的数据集划分。
示例数据覆盖体育、科技、财经、娱乐四类，文本由模板组合生成，便于演示全流程。
"""
import csv
import os
import random
import re
from typing import List, Optional, Tuple

from sklearn.model_selection import train_test_split as _sk_train_test_split

CATEGORIES = ["体育", "科技", "财经", "娱乐"]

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
    rng = random.Random(seed)
    texts: List[str] = []
    labels: List[str] = []
    for category in CATEGORIES:
        templates = _TEMPLATES[category]
        for _ in range(n_per_class):
            template = rng.choice(templates)
            filled = template
            for field in re.findall(r"\{([^}]+)\}", template):
                choices = _FILLERS.get(field, [field])
                filled = filled.replace("{" + field + "}", rng.choice(choices), 1)
            texts.append(filled)
            labels.append(category)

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
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [text_col]
    if labels is not None:
        fieldnames.append("label")
    if predictions is not None:
        fieldnames.append("prediction")

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, text in enumerate(texts):
            row = {text_col: text}
            if labels is not None:
                row["label"] = labels[i]
            if predictions is not None:
                row["prediction"] = predictions[i]
            writer.writerow(row)


def load_csv(
    path: str,
    text_col: str = "text",
    label_col: str = "label",
) -> Tuple[List[str], Optional[List[str]]]:
    """从 CSV 读取文本与标签.

    Returns:
        ``(texts, labels)``；若不存在标签列则 ``labels`` 为 ``None``。
    """
    texts: List[str] = []
    labels: List[str] = []
    has_label = False
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and label_col in reader.fieldnames:
            has_label = True
        for row in reader:
            texts.append(row[text_col])
            if has_label:
                labels.append(row[label_col])
    return texts, labels if has_label else None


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
