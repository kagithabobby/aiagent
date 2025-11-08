# forecast.py
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import joblib
from typing import Tuple, List

MODEL_PATH = "models/lgb_model.joblib"

def train_forecast_model(df: pd.DataFrame, horizon: int = 30, save_model: bool = True):
    """
    Expects preprocessed df containing at least: date, sales and any regressors like is_holiday, promo, price, weather...
    Will create basic lag and rolling features. Returns trained model and metadata.
    """
    df = df.sort_values("date").reset_index(drop=True)

    # Basic features (fast to compute)
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month

    # lag/rolling (assumes time series continuity for chosen series)
    df['lag_7'] = df['sales'].shift(7)
    df['lag_14'] = df['sales'].shift(14)
    df['rolling_7'] = df['sales'].shift(1).rolling(7).mean()

    df = df.dropna().reset_index(drop=True)

    # Choose features automatically (keep numeric and known boolean columns)
    candidate_cols = ['lag_7', 'lag_14', 'rolling_7', 'dayofweek', 'month']
    # add other columns if present
    for col in ['is_holiday', 'promo', 'price', 'weather_rain_mm', 'region']:
        if col in df.columns:
            candidate_cols.append(col)

    H = horizon
    if len(df) <= H + 10:
        raise ValueError("Not enough rows after preprocessing. Need more historical rows for a stable forecast.")

    train = df.iloc[:-H]
    test = df.iloc[-H:]

    X_train, y_train = train[candidate_cols], train['sales']
    X_test, y_test = test[candidate_cols], test['sales']

    dtrain = lgb.Dataset(X_train, label=y_train)
    params = {'objective': 'regression', 'metric': 'rmse', 'verbosity': -1, 'seed': 42}
    model = lgb.train(params, dtrain, num_boost_round=300)

    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    if save_model:
        import os
        os.makedirs("models", exist_ok=True)
        joblib.dump({'model': model, 'features': candidate_cols}, MODEL_PATH)

    return {"model": model, "features": candidate_cols, "test_df": test, "preds": preds, "rmse": rmse, "train_df": train}

def load_model() -> dict:
    import joblib, os
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run train_forecast_model first.")
    return joblib.load(MODEL_PATH)

def predict_with_model(model, features: list, df_recent: pd.DataFrame, horizon: int = 30) -> (pd.DataFrame, np.ndarray):
    """
    Given a trained model and a dataframe of recent history, returns a DataFrame with next horizon predictions.
    This simple function predicts only for last H rows available in provided df_recent (i.e., uses test set style).
    For iterative multi-step forecasting you should implement iterative feeding or a proper dataset extension.
    """
    # Build features like training function expects (assumes df_recent includes date & sales for lags)
    d = df_recent.copy().sort_values("date").reset_index(drop=True)
    d['dayofweek'] = d['date'].dt.dayofweek
    d['month'] = d['date'].dt.month
    d['lag_7'] = d['sales'].shift(7)
    d['lag_14'] = d['sales'].shift(14)
    d['rolling_7'] = d['sales'].shift(1).rolling(7).mean()
    d = d.dropna().reset_index(drop=True)
    X = d[features].iloc[-horizon:]
    preds = model.predict(X)
    result = d.iloc[-horizon:].copy()
    result['predicted'] = preds
    return result, preds
