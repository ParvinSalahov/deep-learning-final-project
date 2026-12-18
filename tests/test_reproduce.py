import json
import shutil
import sys

import pytest
import yaml

from src import reproduce


def test_missing_input_stops_before_training(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["reproduce.py"])
    with pytest.raises(SystemExit) as error:
        reproduce.main()
    assert error.value.code == 2
    assert "transactions_train.csv" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_hm_run_order_isolation_and_output(tmp_path, monkeypatch, capsys):
    shutil.copytree(reproduce.ROOT / "configs", tmp_path / "configs")
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    for name in ("articles", "customers", "transactions_train"):
        (raw / f"{name}.csv").touch()
    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["reproduce.py"])
    steps = []

    def simulate(cmd, *, cwd, env, check):
        assert check and cwd.parent == tmp_path / "runs"
        assert yaml.safe_load((cwd / "configs/contract.yaml").read_text())["raw_dir"] == str(raw)
        step = reproduce.Path(cmd[2]).name
        steps.append(cmd[cmd.index("--split") + 1] if step == "train.py" else step)
        if step == "evaluate_reranker.py":
            report = cwd / "report"
            (report / "part2_retrieval_test_hybrid.json").write_text(json.dumps({
                "num_shoppers": 3, "exact_flat_ip": {"overall_recall@200": 0.5}
            }))
            (report / "part3_reranker_test.json").write_text(json.dumps({
                "shoppers": 3, "metrics": {"retrieval_only": {
                    "all_shoppers": {"ndcg@12": 0.4, "map@12": 0.3}
                }}
            }))

    monkeypatch.setattr(reproduce.subprocess, "run", simulate)
    reproduce.main()
    assert steps == ["prepare_data.py", "popularity_baseline.py", "rerank_train",
                     "validation", "train_reranker.py", "test", "evaluate_reranker.py"]
    output = capsys.readouterr().out
    assert "Recall@200: 0.500000" in output
    assert "NDCG@12=0.400000 MAP@12=0.300000" in output
    assert not (tmp_path / "report").exists()
