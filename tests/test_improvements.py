import numpy as np
import pandas as pd
import pytest

from termdiff.improvements import (
    calibration_metrics,
    contact_mask,
    evaluate,
    validation_halves,
)


def test_contact_rule_filters_joint_inconsistency_without_rewriting_records():
    frame = pd.DataFrame({"pdays": [-1, 30, -1, 20], "previous": [0, 2, 1, 0]})
    before = frame.copy()
    assert contact_mask(frame).tolist() == [True, True, False, False]
    pd.testing.assert_frame_equal(frame, before)


def test_calibration_bins_include_zero_one_and_count_all_rows():
    values = calibration_metrics([0, 0, 1, 1], [0, 0, 1, 1])
    assert values["brier"] == 0 and values["ece"] == 0
    assert sum(row["count"] for row in values["reliability"]) == 4
    assert values["reliability"][0]["count"] == 2
    assert values["reliability"][-1]["count"] == 2
    assert values["reliability"][4]["mean_probability"] is None


@pytest.mark.parametrize("labels,scores", [([], []), ([0], [np.nan]), ([0], [1.1]), ([0, 1], [.5]), ([2], [.5])])
def test_calibration_rejects_invalid_inputs(labels, scores):
    with pytest.raises(ValueError):
        calibration_metrics(labels, scores)


def test_test_labels_do_not_select_prediction_threshold():
    a = evaluate([0, 1], [.4, .6], [0, 0, 1, 1], [.1, .3, .4, .7])
    b = evaluate([1, 0], [.4, .6], [0, 0, 1, 1], [.1, .3, .4, .7])
    assert a["threshold"] == b["threshold"] == .4
    assert a["brier"] != b["brier"]


def test_validation_calibration_and_selection_halves_are_disjoint_and_reproducible():
    frame = pd.DataFrame({"y": ["yes", "no"] * 20}, index=range(100, 140))
    selected, calibrated = validation_halves(frame)
    repeated, _ = validation_halves(frame)
    assert set(selected.index).isdisjoint(calibrated.index)
    assert set(selected.index) | set(calibrated.index) == set(frame.index)
    pd.testing.assert_frame_equal(selected, repeated)
    assert selected.y.value_counts().to_dict() == {"yes": 10, "no": 10}
