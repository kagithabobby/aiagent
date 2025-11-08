# explainer.py
import shap
import pandas as pd
import numpy as np
from typing import List, Tuple

def compute_shap_explanations(model, X_test: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame with Avg SHAP contribution per feature (averaged across X_test rows).
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    # shap_values shape: (n_rows, n_features)
    shap_df = pd.DataFrame(shap_values, columns=X_test.columns)
    mean_contrib = shap_df.mean().sort_values(ascending=False)
    res = pd.DataFrame({'feature': mean_contrib.index, 'avg_shap': mean_contrib.values})
    return res

# map raw feature names to human phrases
FEATURE_PHRASE_MAP = {
    'is_holiday': 'Holiday weeks',
    'promo': 'Promotions',
    'price': 'Price changes',
    'weather_rain_mm': 'Rainfall / weather',
    'lag_7': 'Recent weekly sales (lag7)',
    'lag_14': 'Two-week lag sales',
    'rolling_7': 'Recent moving average',
    'dayofweek': 'Day of week effect',
    'month': 'Monthly/seasonal effect'
}

def make_text_explanation(shap_df: pd.DataFrame, preds: np.ndarray, top_k: int = 3) -> Tuple[str, pd.DataFrame]:
    """
    Build human-readable top-K explanations and a table of top contributions with percent effects
    """
    # compute percent effect relative to mean predicted sales
    base = np.mean(preds) if len(preds)>0 else 1.0
    shap_df = shap_df.copy()
    shap_df['pct_effect'] = (shap_df['avg_shap'] / (base + 1e-9)) * 100
    shap_df['phrase'] = shap_df['feature'].map(FEATURE_PHRASE_MAP).fillna(shap_df['feature'])

    top_pos = shap_df.sort_values('avg_shap', ascending=False).head(top_k)
    top_neg = shap_df.sort_values('avg_shap', ascending=True).head(top_k)

    lines = []
    # positives
    for _, r in top_pos.iterrows():
        lines.append(f"{r['phrase']} increased demand by approx {r['pct_effect']:.1f}%")
    # negatives
    for _, r in top_neg.iterrows():
        lines.append(f"{r['phrase']} decreased demand by approx {abs(r['pct_effect']):.1f}%")

    explanation = " ; ".join(lines) + "."
    return explanation, shap_df.sort_values('avg_shap', ascending=False)

