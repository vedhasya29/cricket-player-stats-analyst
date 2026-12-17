"""Groq API client wrapper, secret loading, JSON parsing, and word-limit guards."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

from src.prompts_loader import load_prompt

# Use OS native trust store when available (prevents Windows local issuer SSL errors)
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def get_groq_config() -> tuple[str | None, str]:
    """Read GROQ_API_KEY and GROQ_MODEL from st.secrets (if available) or .env/env."""
    load_dotenv(override=False)

    api_key: str | None = None
    model: str | None = None

    # Safely check Streamlit secrets without crashing when secrets.toml does not exist
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            api_key = str(st.secrets["GROQ_API_KEY"]).strip()
        if "GROQ_MODEL" in st.secrets:
            model = str(st.secrets["GROQ_MODEL"]).strip()
    except Exception:
        pass

    if not api_key:
        env_key = os.getenv("GROQ_API_KEY", "").strip()
        if env_key and env_key != "your_groq_api_key_here":
            api_key = env_key

    if not model:
        model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL

    return api_key, model


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from LLM output, stripping fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("Model output did not contain a valid JSON object.")
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON output is not a JSON object.")
    return parsed


def _call_groq(
    prompt: str,
    api_key: str,
    model: str,
    temperature: float = 0.1,
    max_tokens: int = 1200,
    json_mode: bool = False,
) -> tuple[str | None, str | None]:
    """Execute a Groq chat completion with structured error handling."""
    if not api_key:
        return None, (
            "GROQ_API_KEY is not configured. Add it to your local .env file "
            "or Streamlit App Secrets to enable AI features."
        )

    try:
        client = Groq(api_key=api_key)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "gpt-oss" in model.lower() or "qwen3" in model.lower():
            kwargs["reasoning_effort"] = "low"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            return None, "Groq API returned an empty response. Please try again."
        return content.strip(), None
    except Exception as exc:
        err_msg = str(exc)
        lower_err = err_msg.lower()
        if "401" in err_msg or "invalid_api_key" in lower_err or "authentication" in lower_err:
            return None, "Groq API authentication failed. Please check that your GROQ_API_KEY is valid."
        if "429" in err_msg or "rate" in lower_err:
            return None, "Groq API rate limit reached. Please wait a few seconds and try again."
        return None, f"Groq API error: {err_msg}"


def question_to_filter_json(
    question: str, api_key: str, model: str = DEFAULT_GROQ_MODEL
) -> tuple[dict[str, Any] | None, str | None]:
    """Convert a plain-English question into a validated filter JSON dictionary."""
    if not question or not question.strip():
        return None, "Please enter a question before submitting."

    system_template = load_prompt("filter_prompt.txt")
    prompt = f"{system_template}\n\nUser Question: {question.strip()}"

    raw, err = _call_groq(
        prompt=prompt,
        api_key=api_key,
        model=model,
        temperature=0.0,
        max_tokens=800,
        json_mode=True,
    )
    if err:
        return None, err

    try:
        parsed = _extract_json_object(raw or "")
        return parsed, None
    except ValueError as exc:
        return None, f"Invalid AI filter JSON output: {exc}"


def summarize_qa_results(
    question: str,
    filter_spec: dict[str, Any],
    filtered_df: pd.DataFrame,
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> tuple[str | None, str | None]:
    """Generate a concise stat-backed answer strictly from filtered Pandas rows."""
    if filtered_df.empty:
        return None, "No matching rows in the uploaded CSV."

    # Send ONLY the needed rows (capped at 15) and required columns — never the whole CSV!
    cols_to_send = [
        "player",
        "team",
        "format",
        "matches",
        "runs",
        "batting_avg_proxy",
        "strike_rate",
        "wickets",
        "economy",
    ]
    available_cols = [c for c in cols_to_send if c in filtered_df.columns]
    compact_rows = filtered_df[available_cols].head(15).to_dict(orient="records")

    template = load_prompt("qa_summary_prompt.txt")
    prompt = template.format(
        question=question.strip(),
        filter_summary=json.dumps(filter_spec, indent=2),
        rows_json=json.dumps(compact_rows, indent=2),
    )

    return _call_groq(
        prompt=prompt,
        api_key=api_key,
        model=model,
        temperature=0.1,
        max_tokens=1000,
    )


def generate_player_comparison(
    player_a_summary: dict[str, Any],
    player_b_summary: dict[str, Any],
    format_scope: str,
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> tuple[str | None, str | None]:
    """Generate a stat-backed comparison for two selected players."""
    template = load_prompt("comparison_prompt.txt")
    prompt = template.format(
        player_a_json=json.dumps(player_a_summary, indent=2),
        player_b_json=json.dumps(player_b_summary, indent=2),
        format_scope=format_scope,
    )

    return _call_groq(
        prompt=prompt,
        api_key=api_key,
        model=model,
        temperature=0.15,
        max_tokens=1200,
    )


def enforce_word_limit(text: str, max_words: int = 150) -> str:
    """Ensure text strictly stays at or below max_words, trimming cleanly at sentence end if needed."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()

    trimmed = " ".join(words[:max_words])
    last_period = max(trimmed.rfind("."), trimmed.rfind("!"), trimmed.rfind("?"))
    if last_period > len(trimmed) // 2:
        return trimmed[: last_period + 1].strip()
    return trimmed.rstrip(" ,;:-") + "."


def generate_match_preview(
    team_a: str,
    team_b: str,
    team_a_summary: dict[str, Any],
    team_b_summary: dict[str, Any],
    format_scope: str,
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> tuple[str | None, str | None]:
    """Generate a grounded match-preview note strictly <= 150 words."""
    template = load_prompt("match_preview_prompt.txt")
    prompt = template.format(
        team_a=team_a,
        team_b=team_b,
        format_scope=format_scope,
        team_a_json=json.dumps(team_a_summary, indent=2),
        team_b_json=json.dumps(team_b_summary, indent=2),
    )

    text, err = _call_groq(
        prompt=prompt,
        api_key=api_key,
        model=model,
        temperature=0.2,
        max_tokens=1000,
    )
    if err or not text:
        return None, err

    return enforce_word_limit(text, max_words=150), None
