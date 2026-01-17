import os
import joblib
import pandas as pd


def test_model_loads_and_predicts():
    base = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base, "model", "model.pkl")
    assert os.path.exists(model_path), "model/model.pkl not found. Run train_model.py first."

    payload = joblib.load(model_path)
    model = payload["model"]
    cols = payload["feature_order"]

    X = pd.DataFrame([[50, 50, 50]], columns=cols)
    pred = model.predict(X)
    assert len(pred) == 1
