"""FastAPI server exposing Company IQ (AI Company Lookup Chatbot), Master CSV API, and DB Sync."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, settings
from app.models import ChatRequest, ChatResponse, CompanyWrite, SaveDecisionRequest, SettingsUpdate
from app.services.csv_store import MasterCSVStore
from app.services.db_sync import sync_csv_to_db
from app.services.file_parser import parse_csv_bytes, parse_excel_bytes, parse_image_bytes
from app.services.orchestrator import ChatOrchestrator
from app.services.web_lookup import WebLookupService

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Company IQ — GSTIN & Contact AI Assistant", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

csv_store = MasterCSVStore(settings.master_csv_path)
web_lookup = WebLookupService()
orchestrator = ChatOrchestrator(csv_store=csv_store, web_lookup=web_lookup)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """Serve the chatbot web application."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """Handle a chat prompt, check Master CSV, fetch real-time web data if needed, and return reply."""
    return await orchestrator.handle_message(req.session_id, req.message)


@app.post("/api/confirm-save", response_model=ChatResponse)
async def confirm_save(req: SaveDecisionRequest) -> ChatResponse:
    """Save or cancel pending web-fetched company details before storing in Master CSV."""
    return orchestrator.confirm_save(req.session_id, req.save_ids, req.action)


@app.post("/api/upload-lookup", response_model=ChatResponse)
async def upload_lookup(
    session_id: str = Form(...),
    file: UploadFile = File(...),
) -> ChatResponse:
    """Parse an uploaded CSV, Excel (.xlsx), or Image file and fetch company details in batch."""
    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    pairs: list[tuple[str, str]] = []
    if ext == ".csv":
        pairs = parse_csv_bytes(content)
    elif ext in {".xlsx", ".xlsm"}:
        pairs = parse_excel_bytes(content)
    elif ext == ".xls":
        raise HTTPException(
            status_code=400,
            detail="Legacy .xls binary format is not supported; please save as .xlsx or .csv and upload again.",
        )
    elif ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        mime = file.content_type or f"image/{ext.lstrip('.')}"
        pairs, _ = await parse_image_bytes(content, mime, filename)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Upload CSV (.csv), Excel (.xlsx), or Image (.png, .jpg, .webp).",
        )

    if not pairs:
        return ChatResponse(
            reply=(
                f"I read **{filename}**, but could not detect any company names. "
                "Make sure the file lists company names (and optional city/location column) clearly."
            ),
            status="not_found",
        )

    if len(pairs) == 1:
        comp, loc = pairs[0]
        prompt = f"{comp}, {loc}" if loc else comp
        return await orchestrator.handle_message(session_id, prompt)

    return await orchestrator.handle_batch(session_id, pairs, source_label=filename)


@app.get("/api/companies")
async def list_companies() -> dict:
    """Return all deduplicated company records stored in Master CSV."""
    records = csv_store.list_all()
    return {
        "count": len(records),
        "records": [r.model_dump() for r in records],
        "csv_path": str(settings.master_csv_path),
        "search_provider": settings.active_search_provider(),
        "llm_provider": settings.active_llm_provider(),
    }


@app.get("/api/companies/export")
async def export_csv() -> FileResponse:
    """Download the Master CSV file."""
    return FileResponse(
        path=settings.master_csv_path,
        media_type="text/csv",
        filename="master_companies.csv",
    )


@app.post("/api/companies")
async def create_company(payload: CompanyWrite) -> dict:
    """Manually add a company row to Master CSV if not already present."""
    record, inserted = csv_store.append_if_new(**payload.model_dump())
    if not inserted:
        raise HTTPException(
            status_code=409,
            detail=f"Duplicate entry: {record.company_name} already exists in Master CSV.",
        )
    return {"created": True, "record": record.model_dump()}


@app.put("/api/companies/{company_id}")
async def update_company(company_id: str, payload: CompanyWrite) -> dict:
    """Update and persist an edited company row in Master CSV."""
    try:
        updated = csv_store.update_record(company_id, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Company record not found.")
    return {"updated": True, "record": updated.model_dump()}


@app.delete("/api/companies/{company_id}")
async def delete_company(company_id: str) -> dict:
    """Delete a company row from Master CSV."""
    deleted = csv_store.delete_record(company_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Company record not found.")
    return {"deleted": True, "company_id": company_id}


@app.post("/api/sync-db")
async def sync_db() -> dict:
    """Sync Master CSV records into the relational SQLite database."""
    result = sync_csv_to_db(csv_store, settings.sqlite_db_path)
    return {**result, "db_path": str(settings.sqlite_db_path)}


@app.get("/api/settings")
async def get_settings() -> dict:
    """Return configured provider status without leaking secret values."""
    return {
        "search_provider": settings.active_search_provider(),
        "llm_provider": settings.active_llm_provider(),
        "has_gemini": bool(settings.gemini_api_key),
        "has_openai": bool(settings.openai_api_key),
        "has_tavily": bool(settings.tavily_api_key),
        "has_serper": bool(settings.serper_api_key),
    }


@app.post("/api/settings")
async def update_settings(payload: SettingsUpdate) -> dict:
    """Update optional LLM/Search API keys in memory and persist to .env."""
    if payload.gemini_api_key is not None:
        settings.gemini_api_key = payload.gemini_api_key.strip()
    if payload.openai_api_key is not None:
        settings.openai_api_key = payload.openai_api_key.strip()
    if payload.tavily_api_key is not None:
        settings.tavily_api_key = payload.tavily_api_key.strip()
    if payload.serper_api_key is not None:
        settings.serper_api_key = payload.serper_api_key.strip()

    env_path = BASE_DIR / ".env"
    env_lines = [
        f"GEMINI_API_KEY={settings.gemini_api_key}",
        f"OPENAI_API_KEY={settings.openai_api_key}",
        f"TAVILY_API_KEY={settings.tavily_api_key}",
        f"SERPER_API_KEY={settings.serper_api_key}",
        f"MASTER_CSV_PATH={settings.master_csv_path}",
        f"SQLITE_DB_PATH={settings.sqlite_db_path}",
    ]
    env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    return await get_settings()
