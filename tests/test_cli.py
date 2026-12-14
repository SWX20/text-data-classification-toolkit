"""命令行接口与批量处理单元测试."""
import pytest

from textkit.batch import BatchProcessor
from textkit.cli import build_parser, main
from textkit.dataset import generate_sample_data, save_csv
from textkit.pipeline import TextClassificationPipeline


def test_build_parser():
    args = build_parser().parse_args(["train", "--data", "x.csv", "--model", "svm"])
    assert args.command == "train"
    assert args.data == "x.csv" and args.model == "svm"


def test_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_predict_subcommand(tmp_path, capsys):
    texts, labels = generate_sample_data(n_per_class=10)
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels)
    model_path = str(tmp_path / "model.joblib")
    pipeline.save_model(model_path)

    assert main(["predict", "--model", model_path, "--text", "湖人队赢得总冠军"]) == 0
    assert "体育" in capsys.readouterr().out


def test_batch_predict_csv(tmp_path):
    texts, labels = generate_sample_data(n_per_class=10)
    pipeline = TextClassificationPipeline()
    pipeline.fit(texts, labels)

    input_csv = str(tmp_path / "input.csv")
    output_csv = str(tmp_path / "output.csv")
    save_csv(input_csv, texts[:5], labels[:5])

    path = BatchProcessor(pipeline).predict_csv(input_csv, output_csv)
    assert path == output_csv
    with open(output_csv, encoding="utf-8-sig") as f:
        content = f.read()
    assert "prediction" in content and "confidence" in content
