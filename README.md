# House Price Prediction — Machine Learning Mini-Project

Web application that estimates the sale price of a house from its characteristics.
Model: **Gradient Boosting** (scikit-learn), selected among 8 regression models by 5-fold cross-validation.

**Authors:** Minyar Lajili & Imen Sioua — **Supervisor:** Ahmed Ben Taleb — IT Business School (ITBS), Nabeul

## Live demo

<img src="docs/qr_render.png" alt="QR code of the live demo" width="160">

Scan the QR code or open: **https://house-price-prediction-w495.onrender.com**
(the free Render service sleeps when unused: the first load can take about a minute.)

![Web application](docs/app_result.png)

## Results

Evaluated on 292 test houses never seen during training (80 % / 20 % split, `random_state = 42`).

| Metric                       | Value   |
| ---------------------------- | ------- |
| R² (test)                    | 0.905   |
| RMSE (typical error)         | $26,967 |
| MAE (mean absolute error)    | $17,181 |
| Mean relative error (MAPE)   | 10.4 %  |
| R² (5-fold cross-validation) | 0.846   |

Estimated prices of the 4 inherited houses: $134,895 · $164,292 · $172,878 · $187,337 (total **$659,401**).
The range shown by the application is "price ± RMSE": a typical error measured on the test set, not a statistical confidence interval.

## Data

- Kaggle "House Prices: Advanced Regression Techniques": 1,460 houses, 24 columns (23 features + `SalePrice`).
- 4 inherited houses without a price (`data/inherited_houses.csv`).
- Pipeline: ordinal encoding → Feature Engineering (6 derived features, 27 features in total) → imputation → standardization → Gradient Boosting (100 trees).

## Architecture

```mermaid
flowchart LR
    U[User browser] -->|form: 21 house features| F[frontend/index.html]
    F -->|POST /predict JSON| A[FastAPI app - backend/app.py]
    A --> P[ml_pipeline.py: encoding + Feature Engineering]
    P --> M[(models/model_pipeline.joblib)]
    M -->|predicted price + typical error| A
    A -->|JSON| F
    T[backend/train.py] -->|trains and saves| M
    D[(data/*.csv)] --> T
```

| Endpoint        | Description                                                                        |
| --------------- | ---------------------------------------------------------------------------------- |
| `GET /`         | Web page (input form)                                                              |
| `GET /health`   | Status, model name and test scores                                                 |
| `POST /predict` | Receives the house characteristics (JSON), returns the price and the typical error |

The model is trained when the service is built (`python backend/train.py`), so the deployed application always uses the same pipeline as the notebook.

## Tools

| Purpose           | Tool                        |
| ----------------- | --------------------------- |
| Language          | Python 3                    |
| Data and ML       | pandas, NumPy, scikit-learn |
| Notebook          | Jupyter (`ML.ipynb`)        |
| API and server    | FastAPI, Uvicorn            |
| Frontend          | HTML, CSS, JavaScript       |
| Code and versions | Git, GitHub, VS Code        |
| Deployment        | Render (Web Service)        |

## Repository structure

```
├── ML.ipynb                 full notebook: EDA, preprocessing, Feature Engineering, 8 models, evaluation, inherited houses
├── backend/
│   ├── ml_pipeline.py       same preprocessing and model as the notebook
│   ├── train.py             trains the final model and saves it in models/
│   ├── app.py               FastAPI API (/predict, /health) that also serves the web page
│   ├── check_predictions.py checks the prices of the 4 inherited houses
│   └── requirements.txt
├── frontend/index.html      input form
├── data/                    the two CSV files
├── models/                  model metadata (the .joblib file is created by train.py)
└── docs/                    QR code and screenshots
```

## Run locally

```bash
python -m venv venv
venv\Scripts\activate                 # Windows (Linux/Mac: source venv/bin/activate)
pip install -r backend/requirements.txt
python backend/train.py               # creates models/model_pipeline.joblib (a few seconds)
python backend/check_predictions.py   # House 1: $134,895 ... Total: $659,401
cd backend
uvicorn app:app --reload
```

Then open http://127.0.0.1:8000

## Deployment on Render

1. Put the code on GitHub.
2. Create a Web Service on Render and connect the GitHub repository (branch `main`).
3. Configure the commands:
   - Build command: `pip install -r backend/requirements.txt && python backend/train.py`
   - Start command: `cd backend && uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Deploy: Render builds the service and the web application goes online.

## Limits

Only 1,460 houses from one city (Ames, Iowa) and no location data. Future work: add location features and try XGBoost.
