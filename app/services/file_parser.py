"""Extract (company_name, location) lists from uploaded CSV, Excel (.xlsx), or Image files."""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import httpx
from openpyxl import load_workbook

from app.config import settings
from app.utils.validators import parse_multi_prompt_fallback, parse_prompt_fallback

COMPANY_COL_ALIASES = {
    "company",
    "company name",
    "company_name",
    "business name",
    "name",
    "firm",
    "firm name",
    "party name",
    "vendor",
    "vendor name",
    "client",
    "client name",
}

CITY_COL_ALIASES = {
    "city",
    "location",
    "place",
    "town",
    "branch",
    "district",
    "location (city)",
}


def _rows_to_company_pairs(rows: list[list[str]]) -> list[tuple[str, str]]:
    """Convert tabular rows (with or without headers) into deduplicated (company, location) pairs."""
    cleaned_rows = [
        [str(c or "").strip() for c in r]
        for r in rows
        if any(str(c or "").strip() for c in r)
    ]
    if not cleaned_rows:
        return []

    first_lower = [c.lower().strip() for c in cleaned_rows[0]]
    comp_idx = next((i for i, h in enumerate(first_lower) if h in COMPANY_COL_ALIASES), None)
    city_idx = next((i for i, h in enumerate(first_lower) if h in CITY_COL_ALIASES), None)

    pairs: list[tuple[str, str]] = []
    start_row = 1 if (comp_idx is not None or city_idx is not None) else 0

    for row in cleaned_rows[start_row:]:
        if comp_idx is not None:
            comp_raw = row[comp_idx] if comp_idx < len(row) else ""
            loc_raw = row[city_idx] if (city_idx is not None and city_idx < len(row)) else ""
            if comp_raw and not loc_raw:
                c, l = parse_prompt_fallback(comp_raw)
                if c:
                    pairs.append((c, l))
            elif comp_raw:
                pairs.append((comp_raw, loc_raw))
        else:
            non_empty = [c for c in row if c]
            if not non_empty:
                continue
            if len(non_empty) == 1:
                c, l = parse_prompt_fallback(non_empty[0])
                if c:
                    pairs.append((c, l))
            else:
                # Two+ columns without headers: treat col 0 as company, col 1 as city if plausible
                col0, col1 = non_empty[0], non_empty[1]
                if len(col1) <= 45 and not col1.isdigit():
                    pairs.append((col0, col1))
                else:
                    c, l = parse_prompt_fallback(col0)
                    if c:
                        pairs.append((c, l))

    return _dedupe_pairs(pairs)


def _dedupe_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for comp, loc in pairs:
        c = comp.strip()
        l = loc.strip()
        key = (c.lower(), l.lower())
        if c and key not in seen:
            seen.add(key)
            out.append((c, l))
    return out[:150]


def parse_csv_bytes(content: bytes) -> list[tuple[str, str]]:
    """Parse uploaded CSV bytes into (company_name, location) pairs."""
    text = ""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text.strip():
        return []
    reader = csv.reader(io.StringIO(text))
    return _rows_to_company_pairs(list(reader))


def parse_excel_bytes(content: bytes) -> list[tuple[str, str]]:
    """Parse uploaded Excel (.xlsx) bytes into (company_name, location) pairs."""
    wb = load_workbook(io.BytesIO(content), data_only=True, read_only=True)
    try:
        ws = wb.active
        if ws is None:
            return []
        rows = [[str(cell if cell is not None else "") for cell in row] for row in ws.iter_rows(values_only=True)]
        return _rows_to_company_pairs(rows)
    finally:
        wb.close()


async def _extract_image_with_gemini(content: bytes, mime_type: str) -> list[tuple[str, str]]:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={settings.gemini_api_key}"
    )
    b64 = base64.b64encode(content).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Extract EVERY company name and its city/location (if shown, else empty string) "
                            "from this image (list, table, screenshot, or card).\n"
                            'Return ONLY JSON: {"items": [{"company_name": "", "location": ""}]}'
                        )
                    },
                    {"inline_data": {"mime_type": mime_type, "data": b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        raw = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw)
        pairs = [
            (str(it.get("company_name", "")).strip(), str(it.get("location", "")).strip())
            for it in parsed.get("items", [])
            if isinstance(it, dict) and str(it.get("company_name", "")).strip()
        ]
        return _dedupe_pairs(pairs)
    except Exception:
        return []


async def _extract_image_with_openai(content: bytes, mime_type: str) -> list[tuple[str, str]]:
    b64 = base64.b64encode(content).decode("ascii")
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract every company name and its city/location (if shown, else empty string) "
                            'from this image. Return JSON: {"items": [{"company_name": "", "location": ""}]}'
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ],
            }
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        parsed = json.loads(data["choices"][0]["message"]["content"])
        pairs = [
            (str(it.get("company_name", "")).strip(), str(it.get("location", "")).strip())
            for it in parsed.get("items", [])
            if isinstance(it, dict) and str(it.get("company_name", "")).strip()
        ]
        return _dedupe_pairs(pairs)
    except Exception:
        return []


def _windows_ocr_sync(image_path: str) -> str:
    """Run built-in Windows WinRT OCR on an image file without external dependencies."""
    escaped_path = image_path.replace("'", "''")
    ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]

function Await($WinRtTask, $ResultType) {{
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}}

$fs = [System.IO.File]::OpenRead('{escaped_path}')
try {{
    $ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    if ($bitmap.BitmapPixelFormat -ne [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8) {{
        $bitmap = [Windows.Graphics.Imaging.SoftwareBitmap]::Convert(
            $bitmap,
            [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
            [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied
        )
    }}
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    if (-not $engine) {{
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('en-US'))
    }}
    $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    ($result.Lines | ForEach-Object {{ $_.Text }}) -join "`n"
}} finally {{
    $fs.Dispose()
}}
"""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


async def parse_image_bytes(content: bytes, mime_type: str, filename: str) -> tuple[list[tuple[str, str]], str]:
    """
    Extract (company_name, location) pairs from an uploaded image using Vision LLM
    if configured, or Windows built-in OCR fallback. Returns (pairs, raw_ocr_text).
    """
    provider = settings.active_llm_provider()
    if provider == "gemini":
        pairs = await _extract_image_with_gemini(content, mime_type)
        if pairs:
            return pairs, ""
    elif provider == "openai":
        pairs = await _extract_image_with_openai(content, mime_type)
        if pairs:
            return pairs, ""

    suffix = Path(filename).suffix or ".png"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        os.close(fd)
        Path(tmp_path).write_bytes(content)
        ocr_text = await asyncio.to_thread(_windows_ocr_sync, tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    if not ocr_text:
        return [], ""
    pairs = parse_multi_prompt_fallback(ocr_text)
    return _dedupe_pairs(pairs), ocr_text
