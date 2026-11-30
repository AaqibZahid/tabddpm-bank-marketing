import numpy as np
import pandas as pd
import pytest
import torch

from termdiff.data import CATEGORICAL, NUMERIC, MixedPreprocessor, split_bank
from termdiff.diffusion import TabDDPM
from termdiff.evaluation import (
    contact_history_violation_rate,
    select_threshold,
    utility,
)


def example_frame(n=200):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({c: rng.integers(0, 30, n) for c in NUMERIC})
    frame["pdays"] = np.where(rng.random(n) < .8, -1, rng.integers(1, 30, n))
    for c in CATEGORICAL:
        frame[c] = rng.choice(["unknown", "known"], n)
    frame["y"] = np.where(np.arange(n) % 5 == 0, "yes", "no")
    return frame


def test_fixed_stratified_nonoverlapping_split():
    frame = example_frame()
    train, val, test = split_bank(frame)
    assert [len(x) for x in (train, val, test)] == [140, 30, 30]
    assert not set(train.index) & set(val.index) and not set(train.index) & set(test.index)
    assert not set(val.index) & set(test.index)
    assert set(train.index) | set(val.index) | set(test.index) == set(frame.index)
    assert all(abs(x.y.eq("yes").mean() - .2) < .01 for x in (train, val, test))
    assert train.equals(split_bank(frame)[0])


def test_preprocessing_roundtrip_and_train_only_bounds():
    train, validation, _ = split_bank(example_frame())
    pre = MixedPreprocessor().fit(train)
    nums, cats = pre.transform(train)
    restored = pre.inverse(nums, cats)
    pd.testing.assert_frame_equal(restored, train.drop(columns="y").reset_index(drop=True)[restored.columns])
    assert set(pre.fitted_index).isdisjoint(validation.index)
    old_bounds = pre.bounds.copy()
    validation.loc[:, "age"] = 1000000
    pre.transform(validation)
    assert pre.bounds == old_bounds
    validation.loc[:, "job"] = "unseen"
    with pytest.raises(ValueError, match="Unknown"):
        pre.transform(validation)


def test_categorical_posterior_matches_bayes_and_normalizes():
    model = TabDDPM(2, [2, 3], timesteps=5, hidden=16)
    x0 = torch.tensor([[.2, .8, .1, .2, .7]])
    xt = torch.tensor([[1., 0., 0., 1., 0.]])
    t = torch.tensor([2])
    result = model.categorical_posterior(x0, xt, t)
    expected = (model.previous[2] * x0[:, :2] + (1-model.previous[2])/2) * (model.alpha[2] * xt[:, :2] + (1-model.alpha[2])/2)
    expected /= expected.sum(1, keepdim=True)
    torch.testing.assert_close(result[:, :2], expected)
    assert all(torch.allclose(p.sum(1), torch.ones(1)) for p in model.slices(result))
    clean = model.one_hot(torch.tensor([[0, 2]]))
    torch.testing.assert_close(model.categorical_posterior(clean, xt, torch.tensor([0])), clean, atol=1e-6, rtol=0)


def test_mixed_gradients_conditioning_and_checkpoint(tmp_path):
    torch.manual_seed(42)
    model = TabDDPM(2, [2, 3], timesteps=5, hidden=16)
    nums, cats, y = torch.randn(16, 2), torch.stack([torch.randint(2, (16,)), torch.randint(3, (16,))], 1), torch.randint(2, (16,))
    loss, gaussian, categorical = model.loss(nums, cats, y)
    assert torch.isfinite(loss) and gaussian > 0 and categorical > 0
    loss.backward()
    assert model.model.label.weight.grad.abs().sum() > 0
    assert model.model.network[-1].weight.grad[:2].abs().sum() > 0
    assert model.model.network[-1].weight.grad[2:].abs().sum() > 0
    model.save(tmp_path / "model.pt")
    restored = TabDDPM.load(tmp_path / "model.pt")
    x1, c1 = model.sample(10, label=1, seed=123)
    x2, c2 = restored.sample(10, label=1, seed=123)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(c1, c2)
    assert c1[:, 0].max() < 2 and c1[:, 1].max() < 3
    assert np.isfinite(x1).all()
    x0, _ = restored.sample(10, label=0, seed=123)
    assert not np.array_equal(x1, x0)


def test_threshold_is_chosen_from_validation_only():
    y = np.array([0, 0, 1, 1])
    scores = np.array([.1, .2, .3, .4])
    threshold = select_threshold(y, scores)
    assert threshold == .3
    assert utility(y, scores, threshold) == {"precision": 1., "recall": 1., "f1": 1., "pr_auc": 1.}


def test_contact_history_constraint_detects_semantic_failures():
    good = pd.DataFrame({"pdays": [-1, 10, 0], "previous": [0, 1, 3]})
    bad = pd.DataFrame({"pdays": [-1, 10], "previous": [2, 0]})
    assert contact_history_violation_rate(good) == 0
    assert contact_history_violation_rate(bad) == 1


def test_ctgan_small_request_keeps_generated_positive_labels():
    from termdiff.run import ctgan_positive

    class Model:
        def set_random_state(self, seed):
            self.seed = seed

        def sample(self, count, **kwargs):
            return pd.DataFrame({"y": ["no", "yes"] * (count // 2), "age": range(count)})

    rows, drawn = ctgan_positive(Model(), 1, 42)
    assert len(rows) == 1 and drawn == 500
    assert rows.iloc[0].y == "yes" and rows.iloc[0].age == 1


def test_ctgan_no_positive_labels_fails_with_bounded_sampling():
    from termdiff.run import ctgan_positive

    class Model:
        calls = 0

        def set_random_state(self, seed):
            pass

        def sample(self, count, **kwargs):
            self.calls += 1
            return pd.DataFrame({"y": ["no"] * count})

    model = Model()
    with pytest.raises(RuntimeError, match="rejection exhausted"):
        ctgan_positive(model, 1, 42)
    assert model.calls == 100


@pytest.mark.parametrize("tamper", ["config", "checkpoint"])
def test_diffusion_reuse_rejects_incompatible_or_tampered_inputs(tmp_path, monkeypatch, tamper):
    import json
    import platform
    import sys

    from termdiff import run
    from termdiff.data import sha256

    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "load_bank", example_frame)
    monkeypatch.setattr(run, "version", lambda _: "test")
    cfg = {"seed": 42, "split_seed": 42, "threads": 1, "smoke_rows": 200}
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg))
    output = tmp_path / "experiments/smoke"
    output.mkdir(parents=True)
    artifact = tmp_path / "artifacts/smoke"
    artifact.mkdir(parents=True)
    raw = tmp_path / "data/raw/bank-full.csv"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"fixture")
    previous_cfg = dict(cfg, seed=99) if tamper == "config" else cfg
    previous = {"metadata": {"status": "smoke", "config": previous_cfg, "dataset_sha256": sha256(raw), "packages": {"torch": "test"}, "python": platform.python_version()}}
    (output / "research.json").write_text(json.dumps(previous))
    checkpoint = artifact / "tabddpm.pt"
    checkpoint.write_bytes(b"tampered checkpoint")
    (output / "artifact-manifest.json").write_text(json.dumps([{"path": "artifacts/smoke/tabddpm.pt", "sha256": "not-the-file-hash"}]))
    monkeypatch.setattr(sys, "argv", ["run", "--config", str(cfg_path), "--reuse-diffusion"])
    message = "identical configuration" if tamper == "config" else "hash mismatch"
    with pytest.raises(ValueError, match=message):
        run.main()
    assert checkpoint.read_bytes() == b"tampered checkpoint"
