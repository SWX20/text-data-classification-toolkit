"""命令行接口与批量处理单元测试."""
import os

import pytest

from textkit.batch import BatchProcessor
from textkit.cli import _normalize_extensions, _write_text, build_parser, main
from textkit.dataset import generate_sample_data, save_csv, split_data
from textkit.pipeline import TextClassificationPipeline


def test_build_parser():
    args = build_parser().parse_args(["train", "--data", "x.csv", "--model", "svm"])
    assert args.command == "train"
    assert args.data == "x.csv" and args.model == "svm"
    preview_args = build_parser().parse_args(
        ["predict", "--input", "x.csv", "--model", "model.joblib"]
    )
    apply_args = build_parser().parse_args(
        ["predict", "--input", "x.csv", "--model", "model.joblib", "--apply"]
    )
    assert preview_args.dry_run is True
    assert apply_args.dry_run is False
    assert _normalize_extensions(".txt, .md") == (".txt", ".md")


def test_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_atomic_text_write_preserves_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "report.md"
    path.write_text("原内容", encoding="utf-8")

    def fail_replace(*args, **kwargs):
        raise OSError("模拟替换失败")

    monkeypatch.setattr("textkit.cli.os.replace", fail_replace)
    with pytest.raises(OSError, match="模拟替换失败"):
        _write_text(str(path), "新内容")
    assert path.read_text(encoding="utf-8") == "原内容"


def test_predict_subcommand(tmp_path, capsys):
    texts, labels = generate_sample_data(n_per_class=10)
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels)
    model_path = str(tmp_path / "model.joblib")
    pipeline.save_model(model_path)

    assert (
        main(
            [
                "predict",
                "--model",
                model_path,
                "--text",
                "湖人队赢得总冠军",
                "--explain",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "体育" in output
    assert "主要依据" in output


def test_batch_predict_csv(tmp_path):
    texts, labels = generate_sample_data(n_per_class=10)
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels)

    input_csv = str(tmp_path / "input.csv")
    output_csv = str(tmp_path / "output.csv")
    save_csv(input_csv, texts[:5], labels[:5])

    path = BatchProcessor(pipeline).predict_csv(
        input_csv, output_csv, dry_run=False, batch_size=2
    )
    assert path == output_csv
    with open(output_csv, encoding="utf-8-sig") as f:
        content = f.read()
    assert "prediction" in content and "confidence" in content


def test_batch_dry_run_does_not_create_output(tmp_path):
    texts, labels = generate_sample_data(n_per_class=5)
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels)
    input_csv = str(tmp_path / "input.csv")
    output_csv = str(tmp_path / "output.csv")
    nested_output_csv = str(tmp_path / "not-created" / "output.csv")
    save_csv(input_csv, texts[:3], labels[:3])

    BatchProcessor(pipeline).predict_csv(input_csv, nested_output_csv)
    assert not os.path.exists(output_csv)
    assert not os.path.exists(os.path.dirname(nested_output_csv))


def test_predict_directory_supports_gb18030(tmp_path):
    texts, labels = generate_sample_data(n_per_class=5)
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels)
    input_dir = tmp_path / "texts"
    input_dir.mkdir()
    (input_dir / "sample.txt").write_bytes(
        "湖人队在总决赛中赢得冠军".encode("gb18030")
    )
    output_csv = tmp_path / "result.csv"
    BatchProcessor(pipeline).predict_directory(
        str(input_dir), str(output_csv), dry_run=False, batch_size=1
    )
    assert output_csv.exists()


def test_batch_predict_refuses_to_overwrite_by_default(tmp_path):
    texts, labels = generate_sample_data(n_per_class=5)
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels)
    input_csv = str(tmp_path / "input.csv")
    output_csv = tmp_path / "output.csv"
    save_csv(input_csv, texts[:3], labels[:3])
    output_csv.write_text("原内容", encoding="utf-8")

    with pytest.raises(ValueError, match="输出文件已存在"):
        BatchProcessor(pipeline).predict_csv(
            input_csv, str(output_csv), dry_run=False
        )
    assert output_csv.read_text(encoding="utf-8") == "原内容"
    with pytest.raises(ValueError, match="不能是同一个文件"):
        BatchProcessor(pipeline).predict_csv(
            input_csv, input_csv, dry_run=False
        )


def test_profile_and_compare_commands(tmp_path, capsys):
    texts, labels = generate_sample_data(n_per_class=6)
    train_x, test_x, train_y, test_y = split_data(texts, labels, test_size=0.34)
    train_path = str(tmp_path / "train.csv")
    test_path = str(tmp_path / "test.csv")
    save_csv(train_path, train_x, train_y)
    save_csv(test_path, test_x, test_y)

    assert (
        main(
            [
                "profile",
                "--data",
                train_path,
                "--test",
                test_path,
                "--near-duplicates",
            ]
        )
        == 0
    )
    profile_output = capsys.readouterr().out
    assert "样本数" in profile_output
    assert "近重复检测阈值" in profile_output

    report_dir = str(tmp_path / "reports")
    assert (
        main(
            [
                "compare",
                "--train",
                train_path,
                "--test",
                test_path,
                "--cv",
                "2",
                "--drop-near-overlap",
                "--similarity-threshold",
                "0.99",
                "--output-dir",
                report_dir,
            ]
        )
        == 0
    )
    assert os.path.exists(os.path.join(report_dir, "benchmark.json"))
    assert os.path.exists(os.path.join(report_dir, "benchmark.md"))


def test_compare_rejects_classes_removed_during_cleaning(tmp_path, capsys):
    train_path = str(tmp_path / "train.csv")
    test_path = str(tmp_path / "test.csv")
    save_csv(
        train_path,
        ["足球比赛精彩", "篮球联赛激烈", "人工智能芯片", "计算机视觉算法"],
        ["体育", "体育", "科技", "科技"],
    )
    save_csv(
        test_path,
        ["足球场上欢呼", "人工智能芯片"],
        ["体育", "科技"],
    )

    exit_code = main(
        [
            "compare",
            "--train",
            train_path,
            "--test",
            test_path,
            "--deduplicate",
            "--drop-overlap",
            "--cv",
            "0",
            "--output-dir",
            str(tmp_path / "reports"),
        ]
    )
    assert exit_code == 2
    assert "清理后训练集与测试集类别不一致" in capsys.readouterr().err
