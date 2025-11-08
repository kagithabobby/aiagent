import streamlit as st
import requests
import pandas as pd
import io

st.set_page_config(page_title="Demand Forecast & Root-Cause Explainability", layout="wide")
st.title("📦 Demand Forecast & Root-Cause Explainability Agent")

st.markdown("Upload your preprocessed time-series CSV (must include: date, sales). Optionally upload `events.csv` (notes about promotions, holidays, weather).")

col1, col2 = st.columns(2)

with col1:
    uploaded = st.file_uploader("1) Upload time-series CSV", type=["csv"])
    horizon = st.number_input("Forecast horizon (days)", value=30, min_value=7, max_value=90, step=1)

with col2:
    events_file = st.file_uploader("Optional: Upload events CSV (columns: date, note)", type=["csv"])
    llm_provider = st.selectbox("LLM provider (for final narration)", options=["openai", "gemini"], index=0)

if uploaded:
    df = pd.read_csv(uploaded)
    if 'date' not in df.columns:
        st.error("CSV must contain a 'date' column.")
        st.stop()
    df['date'] = pd.to_datetime(df['date'])
    st.success(f"Loaded dataset: {df.shape[0]} rows")
    st.write(df.head())

    if st.button("Run forecast & explain"):
        try:
            # Prepare files and data for API call
            files = {'time_series_file': ('time_series.csv', uploaded.getvalue(), 'text/csv')}
            data = {'horizon': horizon, 'llm_provider': llm_provider}
            if events_file:
                files['events_file'] = ('events.csv', events_file.getvalue(), 'text/csv')

            # Call the FastAPI endpoint
            response = requests.post("http://127.0.0.1:8000/forecast_explain", files=files, data=data)

            if response.status_code == 200:
                result = response.json()

                st.success(f"Model trained. RMSE on holdout: {result['rmse']:.2f}")

                # Forecast chart
                forecast_df = pd.DataFrame(result['forecast'])
                forecast_df['date'] = pd.to_datetime(forecast_df['date'])
                forecast_df = forecast_df.set_index('date')
                st.subheader("Forecast: last holdout vs predicted")
                st.line_chart(forecast_df[['sales', 'predicted']])

                # SHAP explanations
                shap_df = pd.DataFrame(result['shap_explanations'])
                st.subheader("Top feature contributions (avg SHAP)")
                st.dataframe(shap_df)

                # Preliminary explanation
                st.subheader("Agent: Preliminary explanation")
                st.info(result['preliminary_explanation'])

                # RAG notes
                st.subheader("RAG: Relevant historical notes")
                for note in result['rag_notes']:
                    st.write(f"- (score {note['score']:.2f}) {note['text']}")

                # LLM narration
                st.subheader("LLM Narration")
                st.write(result['llm_narration'])

            else:
                st.error(f"API Error: {response.status_code} - {response.text}")

        except Exception as e:
            st.error(str(e))
