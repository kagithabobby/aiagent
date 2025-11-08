# Demand Forecast & Root-Cause Explainability Agent (Hackathon)

## What this does
- Trains a LightGBM model on your preprocessed time-series (date + sales + optional regressors)
- Produces a 30-day forecast (holdout-style)
- Computes SHAP attributions and summarizes top drivers
- Uses a small RAG over "events" to surface supporting notes
- Calls an LLM (OpenAI/Gemini placeholder) to synthesize manager-ready explanation

## How to run (local)
1. Create a Python venv and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or venv\\Scripts\\activate on Windows
   pip install -r requirements.txt
   ```

2. Run the FastAPI server:
   ```bash
   uvicorn app:app --reload
   ```

3. Access the API documentation at http://127.0.0.1:8000/docs

4. Use the `/forecast_explain` endpoint to upload CSV files and get results.
