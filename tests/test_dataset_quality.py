"""数据集质量诊断测试."""
import pytest

from textkit.dataset import (
    analyze_near_text_overlap,
    analyze_text_overlap,
    deduplicate_dataset,
    generate_sample_data,
    load_csv,
    profile_dataset,
    remove_near_train_test_overlap,
    remove_train_test_overlap,
    save_csv,
)
from textkit.utils import format_overlap_report


def test_profile_dataset_detects_duplicates():
    profile = profile_dataset(
        ["体育新闻", "体育新闻", "科技新闻"],
        ["体育", "体育", "科技"],
    )
    assert profile["sample_count"] == 3
    assert profile["duplicate_count"] == 1
    assert profile["class_count"] == 2
    assert profile["imbalance_ratio"] == 2.0


def test_generate_sample_data_returns_unique_texts():
    texts, labels = generate_sample_data(n_per_class=30)
    assert len(texts) == len(labels) == 120
    assert len(set(texts)) == len(texts)
    assert set(labels) == {"体育", "科技", "财经", "娱乐"}


def test_analyze_text_overlap():
    overlap = analyze_text_overlap(
        ["共同文本", "训练文本"],
        ["共同文本", "共同文本", "测试文本", "另一测试文本"],
    )
    assert overlap["overlap_count"] == 2
    assert overlap["train_overlap_count"] == 1
    assert overlap["test_overlap_count"] == 2
    assert overlap["unique_overlap_count"] == 1
    assert overlap["train_overlap_ratio"] == 0.5
    assert overlap["test_overlap_ratio"] == 0.5
    assert overlap["unique_train_overlap_ratio"] == 0.5
    assert overlap["unique_test_overlap_ratio"] == pytest.approx(1 / 3)
    assert overlap["examples"] == ["共同文本"]
    report = format_overlap_report(overlap)
    assert "训练集重叠样本：1/2 行（50.00%）" in report
    assert "测试集重叠样本：2/4 行（50.00%）" in report
    assert "唯一重复文本：1 种" in report


def test_deduplicate_dataset_reports_label_conflicts():
    texts, labels, report = deduplicate_dataset(
        ["同一文本", "同一文本", "另一文本"],
        ["体育", "科技", "财经"],
    )
    assert texts == ["同一文本", "另一文本"]
    assert labels == ["体育", "财经"]
    assert report["removed_count"] == 1
    assert report["label_conflict_count"] == 1


def test_remove_train_test_overlap():
    test_texts, test_labels, report = remove_train_test_overlap(
        ["共同文本", "训练文本"],
        ["共同文本", "共同文本", "测试文本"],
        ["体育", "体育", "科技"],
    )
    assert test_texts == ["测试文本"]
    assert test_labels == ["科技"]
    assert report["removed_count"] == 2
    assert report["unique_removed_count"] == 1


def test_analyze_near_text_overlap():
    report = analyze_near_text_overlap(
        ["湖人队在总决赛赢得总冠军", "华为发布人工智能芯片"],
        ["湖人队在总决赛赢得总冠军！", "今天天气很好适合出门散步"],
        threshold=0.8,
    )
    assert report["near_overlap_count"] == 1
    assert report["exact_duplicate_count"] == 0
    assert report["near_duplicate_only_count"] == 1
    assert report["examples"][0]["test_text"].endswith("！")


def test_remove_near_train_test_overlap():
    texts, labels, report = remove_near_train_test_overlap(
        ["湖人队在总决赛赢得总冠军", "华为发布人工智能芯片"],
        ["湖人队在总决赛赢得总冠军！", "今天天气很好适合出门散步"],
        ["体育", "生活"],
        threshold=0.8,
    )
    assert texts == ["今天天气很好适合出门散步"]
    assert labels == ["生活"]
    assert report["removed_count"] == 1


def test_load_csv_reports_missing_text_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("content,label\n文本,体育\n", encoding="utf-8")
    with pytest.raises(ValueError, match="未找到文本列"):
        load_csv(str(path))


def test_load_csv_supports_gb18030(tmp_path):
    path = tmp_path / "gbk.csv"
    path.write_bytes("text,label\n湖人夺得冠军,体育\n".encode("gb18030"))
    texts, labels = load_csv(str(path))
    assert texts == ["湖人夺得冠军"]
    assert labels == ["体育"]


def test_save_csv_validates_lengths(tmp_path):
    with pytest.raises(ValueError, match="标签数量"):
        save_csv(str(tmp_path / "bad.csv"), ["文本1", "文本2"], ["体育"])
