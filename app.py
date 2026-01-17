import os

import joblib
import pandas as pd
from flask import Flask, render_template, request

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model", "model.pkl")

app = Flask(__name__)


def load_model():
    payload = joblib.load(MODEL_PATH)
    return payload["model"], payload["feature_order"], payload["target_name"]


MODEL, FEATURE_ORDER, TARGET_NAME = load_model()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            math_score = float(request.form.get("math_score", ""))
            reading_score = float(request.form.get("reading_score", ""))
            writing_score = float(request.form.get("writing_score", ""))

            # Basic input validation
            for v in (math_score, reading_score, writing_score):
                if v < 0 or v > 100:
                    raise ValueError("Scores must be between 0 and 100.")

            X = pd.DataFrame(
                [[math_score, reading_score, writing_score]],
                columns=FEATURE_ORDER,
            )

            prediction = MODEL.predict(X)[0]

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        target_name=TARGET_NAME,
    )


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    # Local dev only; on Heroku, Gunicorn runs the app.
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
