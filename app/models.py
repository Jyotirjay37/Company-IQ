"""Pydantic data contracts for chat requests, company records, and disambiguation."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class CompanyRecord(BaseModel):
    """Canonical company record stored in the Master CSV and synced to companymaster DB."""

    company_id: str
    company_name: str
    normalized_name: str
    location: str
    state: str = ""
    address: str = ""
    pincode: str = ""
    gstin: str = ""
    pan_no: str = ""
    msme_no: str = ""
    contact_person: str = ""
    contact_post: str = ""
    contact_number: str = ""
    email: str = ""
    website: str = ""
    source_url: str = ""
    fetched_at: str = ""


class CompanyCandidate(BaseModel):
    """Candidate company discovered during live web search before confirmation."""

    company_name: str
    location: str
    state: str = ""
    address: str = ""
    pincode: str = ""
    gstin: str = ""
    pan_no: str = ""
    msme_no: str = ""
    contact_person: str = ""
    contact_post: str = ""
    contact_number: str = ""
    email: str = ""
    website: str = ""
    source_url: str = ""
    snippet: str = ""


class ChatRequest(BaseModel):
    """Incoming chat message from the user."""

    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class BatchItemResult(BaseModel):
    """Per-company outcome inside a multi-company prompt or uploaded file batch."""

    query_company: str
    query_location: str = ""
    status: Literal["found_cache", "found_web", "confirm_save", "disambiguate", "not_found"]
    company: Optional[CompanyRecord] = None
    candidates: list[CompanyCandidate] = Field(default_factory=list)
    save_id: str = ""
    csv_saved: bool = False
    note: str = ""


class ChatResponse(BaseModel):
    """Structured chatbot reply returned to the UI."""

    reply: str
    status: Literal[
        "found_cache",
        "found_web",
        "confirm_save",
        "disambiguate",
        "need_info",
        "not_found",
        "general",
        "batch",
    ]
    company: Optional[CompanyRecord] = None
    candidates: list[CompanyCandidate] = Field(default_factory=list)
    batch_results: list[BatchItemResult] = Field(default_factory=list)
    save_id: str = ""
    csv_saved: bool = False
    search_provider: str = ""


class SaveDecisionRequest(BaseModel):
    """User decision to save or cancel pending web-fetched company details."""

    session_id: str = Field(..., min_length=1)
    save_ids: list[str] = Field(default_factory=list)
    action: Literal["save", "cancel"]


class SettingsUpdate(BaseModel):
    """Optional API keys updated from the Settings UI."""

    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None
    serper_api_key: Optional[str] = None


class CompanyWrite(BaseModel):
    """Payload for manually adding or editing a company row in Master CSV."""

    company_name: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    state: str = ""
    address: str = ""
    pincode: str = ""
    gstin: str = ""
    pan_no: str = ""
    msme_no: str = ""
    contact_person: str = ""
    contact_post: str = ""
    contact_number: str = ""
    email: str = ""
    website: str = ""
    source_url: str = ""
