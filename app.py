# app.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
from forecast import train_forecast_model, predict_with_model, load_model
from explainer import compute_shap_explanations, make_text_explanation
from rag import SimpleRAG, build_rag_from_events
from llm_client import call_llm
import joblib
import os
import io

app = FastAPI(title="Demand Forecast & Root-Cause Explainability Agent", description="API for demand forecasting with explanations using SHAP, RAG, and LLM.")

@app.get("/")
async def root():
    return {"message": "Welcome to the Demand Forecast API. Use POST /forecast_explain to upload CSV and get results. Docs at /docs"}

@app.post("/forecast_explain")
async def forecast_explain(
    time_series_file: UploadFile = File(...),
    events_file: UploadFile = File(None),
    horizon: int = Form(30),
    llm_provider: str = Form("openai")
):
    """
    Upload time-series CSV (must include: date, sales). Optionally upload events CSV (columns: date, note).
    Returns forecast, SHAP explanations, RAG notes, and LLM narration.
    """
    try:
        # Read time-series CSV
        contents = await time_series_file.read()
        df = pd.read_csv(io.BytesIO(contents))
        if 'date' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must contain a 'date' column.")
        df['date'] = pd.to_datetime(df['date'])

        # Train model
        meta = train_forecast_model(df, horizon, save_model=True)
        model = meta['model']
        features = meta['features']
        test_df = meta['test_df']
        preds = meta['preds']
        rmse = meta['rmse']

        # Compute SHAP explanations
        shap_df = compute_shap_explanations(model, test_df[features])
        text_expl, shap_table = make_text_explanation(shap_df, preds, top_k=3)

        # Build RAG
        if events_file:
            events_contents = await events_file.read()
            events_df = pd.read_csv(io.BytesIO(events_contents), parse_dates=['date'])
            if 'note' not in events_df.columns:
                events_df['note'] = events_df.iloc[:, 1].astype(str)
            rag = build_rag_from_events(events_df, text_col='note')
        else:
            demo_texts = [
                "Holiday week (Diwali) increased footfall in Region A and boosted sales of packaged foods.",
                "Regional promotion for electronics was held last month and increased buys by ~20%.",
                "Unseasonal rainfall decreased footfall for outdoor category last July."
            ]
            rag = SimpleRAG(demo_texts)

        # Query RAG
        query_text = " ".join(shap_table['feature'].head(3).tolist())
        hits = rag.query(query_text, topk=3)

        # LLM prompt
        prompt = f"""
You are an analytics assistant. Given a {horizon}-day demand forecast and the following explanation summary:
{str(text_expl)}

Also consider these historical notes:
{chr(10).join([f"- {t[0]}" for t in hits])}

Write a concise 2-sentence manager-ready explanation of WHY recent demand changed and one recommended action.
"""
        llm_text = call_llm(prompt, provider=llm_provider, max_tokens=200)

        # Prepare forecast data
        forecast_data = test_df[['date', 'sales']].copy()
        forecast_data['predicted'] = preds
        forecast_data['date'] = forecast_data['date'].dt.strftime('%Y-%m-%d')

        # Prepare response
        response = {
            "rmse": rmse,
            "forecast": forecast_data.to_dict(orient='records'),
            "shap_explanations": shap_table.to_dict(orient='records'),
            "preliminary_explanation": text_expl,
            "rag_notes": [{"text": txt, "score": score} for txt, score in hits],
            "llm_narration": llm_text
        }

        return JSONResponse(content=response)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
