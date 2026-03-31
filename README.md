"""Calls Google Gemini API to generate a natural language description of a gesture."""

import os
import google.generativeai as genai

genai.configure(api_key=os.environ["GEMINI_API_KEY"])
_model = genai.GenerativeModel("gemini-1.5-flash")


def describe_gesture(label: str) -> str:
    """Returns a short description of what the gesture means."""
    prompt = (
        f"In one short sentence (max 12 words), describe what the hand gesture "
        f"'{label.replace('_', ' ')}' typically communicates."
    )
    try:
        response = _model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"[GenAI error: {e}]"
