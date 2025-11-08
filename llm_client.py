# llm_client.py
import os
import dotenv
dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def call_llm(prompt: str, provider: str = "openai", max_tokens: int = 150) -> str:
    """
    provider: "openai" or "gemini" (if configured). This function is intentionally minimal.
    Replace with your company's preferred authenticated client call.
    """
    if provider == "openai":
        try:
            import openai
        except ImportError:
            return "OpenAI client not installed; please pip install openai and set OPENAI_API_KEY."

        openai.api_key = OPENAI_API_KEY
        if not OPENAI_API_KEY:
            return "OpenAI API key not set. Put OPENAI_API_KEY in .env."

        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini" if hasattr(openai, "gpt4o") else "gpt-4o",
            messages=[{"role":"system","content":"You are a concise analytics assistant."},
                      {"role":"user","content":prompt}],
            max_tokens=max_tokens,
            temperature=0.2
        )
        # adapt to returned response shape
        text = resp['choices'][0]['message']['content'].strip()
        return text

    elif provider == "gemini":
        try:
            import google.generativeai as genai
        except ImportError:
            return "Google Generative AI client not installed; please pip install google-generativeai and set GEMINI_API_KEY."

        genai.configure(api_key=GEMINI_API_KEY)
        if not GEMINI_API_KEY:
            return "Gemini API key not set. Put GEMINI_API_KEY in .env."

        model = genai.GenerativeModel("gemini-2.0-flash-exp")
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.2
                )
            )
            text = response.text.strip()
            return text
        except Exception as e:
            models = genai.list_models()
            available = [m.name for m in models if 'generateContent' in m.supported_generation_methods]
            return f"Error: {str(e)}. Available models: {available}"
    else:
        return "Unknown LLM provider."

