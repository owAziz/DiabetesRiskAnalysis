"""The page must return the saved random forest's scores, not a fixed guess."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.clean import THIN_TABLE_PATH, prepare_table
from diabetes_risk.evaluate import LABELS
from diabetes_risk.serve import load_model, predict_scores
from diabetes_risk.split import SPLIT_PATH
from diabetes_risk.train import FEATURES


def _validation_sample(n_per_class=20):
    split = pd.read_csv(SPLIT_PATH)
    val_ids = split.loc[split["split"] == "validation", "row_id"]
    thin = pd.read_parquet(THIN_TABLE_PATH, filters=[("row_id", "in", val_ids.tolist())])
    table = prepare_table(thin)
    table = table.loc[table["target"].notna()].merge(
        split, on="row_id", how="inner", validate="one_to_one"
    )
    parts = [
        group.sample(n=n_per_class, random_state=0)
        for _, group in table.groupby("target", sort=False)
    ]
    return pd.concat(parts, ignore_index=True)


def test_page_scores_match_the_saved_forest():
    table = _validation_sample()
    model = load_model()
    class_order = [str(label) for label in model.classes_]
    expected = model.predict_proba(table[FEATURES])
    page = []
    for row in table.itertuples(index=False):
        scores = predict_scores({name: getattr(row, name) for name in FEATURES}, model)
        assert list(scores) == LABELS
        assert abs(sum(scores.values()) - 1) < 1e-6
        page.append([scores[label] for label in class_order])
    np.testing.assert_allclose(page, expected, atol=1e-8)
    page_class = [class_order[int(i)] for i in np.argmax(page, axis=1)]
    assert page_class == list(model.predict(table[FEATURES]))


def test_different_answers_get_different_scores():
    model = load_model()
    low = {
        "age": 30, "bmi": 22.0, "sugar_drinks": 0.0, "any_exercise": True,
        "heavy_drinker": False, "smoker_status": "never",
        "smokeless_tobacco": "not_at_all", "ecigarette": "never", "sex": "female",
    }
    high = {
        "age": 72, "bmi": 38.0, "sugar_drinks": 2.0, "any_exercise": False,
        "heavy_drinker": False, "smoker_status": "current_every_day",
        "smokeless_tobacco": "not_at_all", "ecigarette": "never", "sex": "male",
    }
    low_scores = predict_scores(low, model)
    high_scores = predict_scores(high, model)
    assert high_scores["diabetes"] > low_scores["diabetes"]
    assert not np.allclose(
        [low_scores[label] for label in LABELS],
        [high_scores[label] for label in LABELS],
    )


def test_missing_input_is_rejected():
    try:
        predict_scores({"age": 40})
    except KeyError as exc:
        assert "bmi" in str(exc)
    else:
        raise AssertionError("expected KeyError")
