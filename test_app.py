from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ART = Path(__file__).parent / "artifacts"
FEATURES = ["log_amount", "is_transfer", "hour"]


def make_features(d):
    return pd.DataFrame({
        "log_amount": np.log1p(d["amount"]),
        "is_transfer": (d["type"] == "TRANSFER").astype(int),
        "hour": d["step"] % 24,
    })


def test_model_gives_valid_probabilities():
    model = joblib.load(ART / "lgbm.joblib")
    sample = pd.read_csv(ART / "sample_transactions.csv")
    probs = model.predict_proba(make_features(sample)[FEATURES])[:, 1]
    assert model.n_features_in_ == 3
    assert len(probs) == len(sample)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_score_files_are_consistent():
    d = np.load(ART / "scores.npz")
    for part in ["val", "test"]:
        scores, labels = d[f"{part}_scores"], d[f"{part}_y"]
        assert len(scores) == len(labels)
        assert set(np.unique(labels)) <= {0, 1}
        assert ((scores >= 0) & (scores <= 1)).all()


def test_fraud_is_more_common_in_test_than_validation():
    d = np.load(ART / "scores.npz")
    assert d["test_y"].mean() > d["val_y"].mean()


def test_reference_data_matches_model_features():
    ref = pd.read_csv(ART / "train_reference.csv")
    assert list(ref.columns) == FEATURES


def test_no_balance_columns_are_used():
    assert not any("balance" in name for name in FEATURES)
