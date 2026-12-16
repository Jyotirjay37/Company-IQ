"""Optional LLM client (Gemini / OpenAI) for structured extraction and general Q&A."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import httpx

from app.config import settings
from app.utils.validators import extract_gstins, parse_multi_prompt_fallback, parse_prompt_fallback


async def _call_gemini_json(prompt: str) -> Optional[dict[str, Any]]:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={settings.gemini_api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    except Exception:
        return None


async def _call_gemini_text(prompt: str, use_google_search: bool = True) -> Optional[str]:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={settings.gemini_api_key}"
    )
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3},
    }
    if use_google_search:
        payload["tools"] = [{"google_search": {}}]
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        return "\n".join(p.get("text", "") for p in parts if p.get("text")).strip() or None
    except Exception:
        return None


async def _call_openai_json(prompt: str) -> Optional[dict[str, Any]]:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return json.loads(text)
    except Exception:
        return None


async def _call_openai_text(prompt: str) -> Optional[str]:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0.3,
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful AI assistant for Indian business lookups and general questions. Be concise and accurate.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip() or None
    except Exception:
        return None


async def call_llm_json(prompt: str) -> Optional[dict[str, Any]]:
    """Invoke configured LLM provider for structured JSON output, or return None."""
    provider = settings.active_llm_provider()
    if provider == "gemini":
        return await _call_gemini_json(prompt)
    if provider == "openai":
        return await _call_openai_json(prompt)
    return None


async def call_llm_text(prompt: str) -> Optional[str]:
    """Invoke configured LLM provider for natural language text answers."""
    provider = settings.active_llm_provider()
    if provider == "gemini":
        return await _call_gemini_text(prompt, use_google_search=True)
    if provider == "openai":
        return await _call_openai_text(prompt)
    return None


async def extract_companies_batch(message: str) -> list[tuple[str, str]]:
    """
    Extract 1 or many (company_name, location) pairs from a free-form prompt.
    Returns empty list if the prompt is a general/conceptual question rather than company lookup(s).
    """
    if settings.active_llm_provider() != "built-in-nlp":
        prompt = (
            "Analyze the user's message. It may be:\n"
            "A) A general question, greeting, or CSV inventory question (e.g. 'What is GSTIN?', 'How many companies in CSV?').\n"
            "B) One OR MANY company lookup requests in any natural format (comma-separated, newline-separated, prose, with or without cities, e.g. 'TCS pune, TCS Ahmedabad', 'Infosys, Wipro, Reliance').\n"
            "C) One OR MANY 15-character Indian GSTIN numbers (e.g. '23AAACJ5347C1Z1'); put the exact GSTIN in company_name (with location='' unless a city is given).\n"
            "Fix minor city spelling typos (e.g. 'Ahemdabad' -> 'Ahmedabad') if obvious.\n"
            'Return ONLY JSON: {"is_company_query": true/false, "items": [{"company_name": "...", "location": "..."}]}.\n'
            "If A (general question), set is_company_query=false and items=[].\n\n"
            f"User message:\n{message}"
        )
        res = await call_llm_json(prompt)
        if isinstance(res, dict):
            if res.get("is_company_query") is False and not extract_gstins(message.upper()):
                return []
            raw_items = res.get("items") or []
            if isinstance(raw_items, list) and raw_items:
                out: list[tuple[str, str]] = []
                for it in raw_items:
                    if isinstance(it, dict) and str(it.get("company_name", "")).strip():
                        out.append(
                            (
                                str(it.get("company_name", "")).strip(),
                                str(it.get("location", "")).strip(),
                            )
                        )
                if out:
                    return out[:150]

    return parse_multi_prompt_fallback(message)


def parse_selection_reply(message: str, total_options: int) -> Optional[int]:
    """Parse user selection like '1', 'option 2', '#3' into 0-based index."""
    cleaned = message.strip().lower()
    m = re.search(r"\b(?:option|choice|select|pick|number|no\.?)?\s*#?\s*(\d+)\b", cleaned)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < total_options:
            return idx
    return None
