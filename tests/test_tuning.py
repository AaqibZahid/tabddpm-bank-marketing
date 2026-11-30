from copy import deepcopy

import pytest

from termdiff.tuning import select_budgets


def studies():
    base = {"metadata": {"status": "completed"}, "experiments": []}
    for method in ("TabDDPM", "CTGAN"):
        for ratio in (0.5, 1.0):
            for seed in (42, 43, 44):
                base["experiments"].append({"method": method, "ratio": ratio, "seed": seed,
                                            "validation_pr_auc": .4, "pr_auc": .9})
    longer = deepcopy(base)
    longer["metadata"]["status"] = "validation-only"
    for row in longer["experiments"]:
        row["validation_pr_auc"] += .01 if row["method"] == "TabDDPM" else -.01
    return base, longer


def test_per_model_budget_selection_uses_validation_not_test_scores():
    base, longer = studies()
    result = select_budgets(base, longer)
    assert [row["selected_budget"] for row in result] == ["long", "base"]
    for row in base["experiments"]:
        row["pr_auc"] = 0
    assert select_budgets(base, longer) == result


def test_budget_selection_requires_complete_validation_pilot():
    base, longer = studies()
    longer["experiments"].pop()
    with pytest.raises(ValueError):
        select_budgets(base, longer)
    base, longer = studies()
    longer["metadata"]["status"] = "completed"
    with pytest.raises(ValueError):
        select_budgets(base, longer)
