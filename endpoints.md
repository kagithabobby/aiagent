# API Endpoints

This document lists the available endpoints in the Demand Forecast & Root-Cause Explainability Agent API.

The API is running on `http://127.0.0.1:8000`.

## Endpoints

### GET http://127.0.0.1:8000/
- **Description**: Returns a welcome message and basic information about the API.
- **Response**: JSON object with a message and documentation link.

### POST http://127.0.0.1:8000/forecast_explain
- **Description**: Upload time-series CSV (required: date, sales) and optionally events CSV (date, note). Performs demand forecasting with SHAP explanations, RAG notes, and LLM narration.
- **Parameters**:
  - `time_series_file`: CSV file upload (required)
  - `events_file`: CSV file upload (optional)
  - `horizon`: Integer (default 30, min 7, max 90)
  - `llm_provider`: String ("openai" or "gemini", default "openai")
- **Response**: JSON object containing RMSE, forecast data, SHAP explanations, preliminary explanation, RAG notes, and LLM narration.
