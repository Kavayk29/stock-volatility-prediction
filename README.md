# Stock Volatility Prediction

An end-to-end machine learning system that predicts near-term stock volatility from historical price and volume data, served as a REST API. It covers the full pipeline from raw data ingestion through feature engineering, model training, and inference — packaged with Docker for deployment.

## What it does

Given a stock ticker, the API downloads recent price history (via `yfinance`), engineers a rich set of technical features, and returns a predicted volatility value from a trained XGBoost model.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL"}'
```

```json
{
  "ticker": "AAPL",
  "predicted_volatility": 0.0234
}
```

## Results

Trained on 28 US stocks from 2010 to 2023 and tested on 2 January 2025 to 7 December 2026 (13,552 rows). The target is the standard deviation of daily log returns over the next 5 trading days.

| Model | MAE | R² |
|---|---|---|
| **XGBoost** | **0.0080** | **0.24** |
| Baseline: last 20 days' volatility | 0.0090 | 0.06 |
| Baseline: training average | 0.0087 | -0.05 |

Data is downloaded fresh from Yahoo Finance, so your numbers will differ slightly.

## Pipeline

```
Download Data → Data Cleaning → Feature Engineering → Target Generation → XGBoost → Model Evaluation
```

## Feature engineering

Features are built from raw OHLCV data through a modular pipeline (`src/features/`), including:

- **Log returns**
- **Rolling window statistics**
- **Moving averages**
- **RSI** (Relative Strength Index)
- **MACD** (Moving Average Convergence Divergence)
- **Bollinger Bands**
- **Volume-based features**
- **Price action features**

Each is a standalone, composable step chained together in `feature_pipeline.py`, making it easy to add or swap features.

## Serving

The trained model is exposed via a FastAPI app (`src/app/api.py`):

- `GET /` – health check
- `POST /predict` – takes a `{"ticker": "..."}` payload, runs live data through the same feature pipeline used in training, and returns the predicted volatility

Inference (`src/inference/`) pulls fresh data for the requested ticker, applies the feature pipeline, and loads the serialized XGBoost model + feature column list (`saved_models/xgboost_model.pkl`, `saved_models/feature_columns.pkl`) to generate a prediction.

## Tech stack

- **Data**: `yfinance`, `pandas`, `numpy`, `pyarrow`
- **Modeling**: `scikit-learn`, `xgboost`
- **Serving**: `FastAPI`, `uvicorn`, `pydantic`
- **Deployment**: Docker

## Project structure

```
src/
├── app/            # FastAPI app and request/response schemas
├── inference/       # live data loading, feature application, and prediction
├── features/        # modular technical-indicator feature builders
├── model/            # training, evaluation and feature importance
├── targets/           # volatility target generation
├── data/               # download and train/validation/test split
└── preprocessing/       # data cleaning

data/
├── raw/
└── processed/

saved_models/            # created by training, not stored in the repo
├── xgboost_model.pkl
└── feature_columns.pkl
```

## Setup

```bash
pip install -r requirements.txt
```

## Train the model

The trained model isn't stored in this repo, so train it once before starting the API or building the Docker image. Run these from the project root, in order:

```bash
python -m src.data.download_data               # daily prices for 28 US stocks since 2010
python -m src.preprocessing.clean_data
python -m src.features.run_features_pipeline
python -m src.features.add_target_feature      # 5-day future volatility
python -m src.data.train_val_test_split        # train to 2023, validate on 2024, test from 2025
python -m src.model.train                      # saves to saved_models/
python -m src.model.evaluate                   # MAE, RMSE and R² on the test set
```

## Running the API

```bash
uvicorn src.app.api:app --host 0.0.0.0 --port 8000
```

Or with Docker:

```bash
docker build -t stock-volatility .
docker run -p 8000:8000 stock-volatility
```

## Roadmap

- Swap/augment the XGBoost model with an FT-Transformer for tabular time-series features
- SHAP-based explainability for individual predictions
- Expand evaluation metrics and backtesting
