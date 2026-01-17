# ANA 680 – Student Performance Predictor (Flask + scikit-learn + Heroku)

This project trains a simple multi-class model to predict a student’s **race/ethnicity** from:
- math score
- reading score
- writing score

It then serves a small Flask web app (`index.html`) that accepts user input and returns the prediction.

## 1) Train + save the model (.pkl)

From the project root:

```bash
python train_model.py --csv StudentsPerformance.csv --out model/model.pkl
```

> On Heroku, `model/model.pkl` is loaded at app startup.

## 2) Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open: http://127.0.0.1:5000

## 3) Deploy to Heroku

You can deploy either:
- **Heroku Dashboard GitHub integration** (auto deploys)
- **GitHub Actions** (workflow included)

Key files for Heroku:
- `Procfile` (Gunicorn start command)
- `requirements.txt`
- `.python-version`

## 4) CI/CD (GitHub Actions)

Workflow: `.github/workflows/ci-cd.yml`

Add these repository secrets:
- `HEROKU_API_KEY`
- `HEROKU_APP_NAME`
- `HEROKU_EMAIL`

Then every push to `main` will:
1. run tests
2. deploy to Heroku (if tests pass)
