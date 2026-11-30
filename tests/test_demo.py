import json

import pytest

from termdiff import demo


def test_comparison_reports_before_after_and_requires_complete_matrix():
    rows = []
    for method in ("Real only", "Random oversampling", "CTGAN", "TabDDPM"):
        for ratio in ((0,) if method == "Real only" else (.5, 1.0)):
            rows.append({"method": method, "ratio": ratio, "pr_auc": .5 if ratio == 0 else .4,
                         "precision": .6, "recall": .5, "f1": .55})
    result = demo.comparison({"experiments": rows})
    assert len(result) == 7
    assert result[0]["ap_change_vs_real_only"] == 0
    assert result[-1]["ap_change_vs_real_only"] == pytest.approx(-.1)
    with pytest.raises(ValueError, match="Missing original experiment"):
        demo.comparison({"experiments": rows[:-1]})


def test_terminal_demo_runs_both_models_and_saves_actual_responses(tmp_path, monkeypatch, capsys):
    rows = [{"method": method, "ratio": ratio, "pr_auc": .5, "precision": .6, "recall": .5, "f1": .55}
            for method in ("Real only", "Random oversampling", "CTGAN", "TabDDPM")
            for ratio in ((0,) if method == "Real only" else (.5, 1.0))]
    summary = tmp_path / "results/summaries/research.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"metadata": {"status": "completed"}, "experiments": rows}))
    calls = []

    class FakeService:
        def __init__(self, root):
            assert root == tmp_path
            self.profiles = {"original": {}}

        def generate(self, **settings):
            calls.append(settings)
            row = {"age": 30, "job": "admin.", "balance": 10, "y": "yes",
                   "subscription_probability": .2, "predicted_subscription": "no"}
            return {"columns": list(row), "records": [row], "generation_seconds": .1, "prediction_seconds": .01}

    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setattr(demo, "GeneratorService", FakeService)
    result = demo.main(["--rows", "1"])
    assert [call["model"] for call in calls] == ["tabddpm", "ctgan"]
    assert result["training_started"] is False
    assert len(list((tmp_path / "artifacts/demo").glob("*.csv"))) == 2
    assert "0.200" in capsys.readouterr().out


def test_terminal_demo_rejects_invalid_generation_request():
    with pytest.raises(SystemExit):
        demo.main(["--rows", "0"])
