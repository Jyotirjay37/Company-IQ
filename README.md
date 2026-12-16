# 🏢 Company IQ

> **AI-Powered Business Lookup, GSTIN Verification & ERP Master Onboarding Assistant**

**Company IQ** helps you discover, verify, and store genuine Indian business details (`Company Name`, `City`, `State`, `Address`, `Pincode`, `GSTIN`, `PAN`, `MSME`, `Contact Person`, `Designation`, `Phone`, `Email`, and `Official Website`) from live web sources into a deduplicated **Master CSV** (`data/master_companies.csv`) and a formalized 72-column SQLite **`companymaster`** table (`data/companies.db`).

---

## ✨ Key Features

- 🔍 **Flexible Real-Time Lookup** — Search by company name + city (`Tata Motors Pune`), company name alone (`Nestle India`), or directly by **15-character GSTIN** (`23AA****0077F1ZU`) for fast portal + web extraction.
- 🧠 **Smart Cache Deduplication** — Checks `data/master_companies.csv` first (by exact GSTIN or normalized name + city) so existing companies are returned instantly without duplicate entries.
- 🏬 **Multi-Outlet & Multi-City Disambiguation** — Detects multiple branches in a city (e.g., `Domino's Indore`) or across India and lets you pick the exact match before proceeding.
- 🧾 **Proprietorship Trade Name Intelligence** — Automatically prefers the commercial **Trade Name** (e.g., `M/S SINGHAL STORES`) over an individual proprietor's personal name, recording the owner as `Proprietor`.
- 🌐 **Deep Website & Footer Contact Extraction** — Verifies genuine company domains (filtering out directories, webmail, and lookalikes) and parses Schema.org JSON-LD, `<header>`, `mailto:`/`tel:` links, `<footer>`, and `/contact` sub-pages for emails and phone numbers.
- 📦 **Bulk Prompts & File Uploads** — Paste 2 to 100+ companies in one prompt or upload **CSV** (`.csv`), **Excel** (`.xlsx`), or **Images** (`.png`, `.jpg`, `.webp`) via Vision AI or built-in Windows WinRT OCR.
- ✅ **Save / Cancel Gate & Editable Master Drawer** — Review web-fetched details before saving (`Save to CSV` / `Cancel`), and edit, add, filter, delete, or export rows inside the slide-over **Master CSV Store** sidebar.
- 🗄️ **ERP-Ready Database Sync (`companymaster`)** — One-click **Sync to SQLite DB** populates `data/companies.db` (`schema.sql`) with auto-generated `CompanyId` (`00001`, ...), 4-char `ShortName`, and ERP defaults.
- 🔑 **Works With or Without API Keys** — Runs out of the box using free `ddgs` search, OpenStreetMap Nominatim, direct GST portals (`piceapp.com`, `razorpay.com`, `gstserver.com`), and deterministic NLP/regex; optionally upgrades with `GEMINI_API_KEY` (Google Search Grounding), `OPENAI_API_KEY`, `TAVILY_API_KEY`, or `SERPER_API_KEY`.

---

## 🛠️ Tech Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, HTTPX, BeautifulSoup4
- **Search & Matching:** `ddgs`, RapidFuzz, OpenStreetMap Nominatim, optional Gemini / OpenAI / Tavily / Serper APIs
- **Storage & Files:** FileLock CSV Store, SQLite 3 (`companymaster`), OpenPyXL (`.xlsx`), Windows WinRT OCR

---

## 🚀 Quick Start

1. **Install dependencies** (inside `.venv`):
   ```powershell
   .venv\Scripts\pip install -r requirements.txt
   ```
2. *(Optional)* Copy `.env.example` to `.env` and add `GEMINI_API_KEY`, `OPENAI_API_KEY`, `TAVILY_API_KEY`, or `SERPER_API_KEY` (or configure via the **API Keys** button in the UI).
3. **Start Company IQ**:
   ```powershell
   .venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Open **http://127.0.0.1:8000** in your browser.

---

## 🧪 Run Tests & Inspect Database

- **Run automated test suite (`pytest`):**
  ```powershell
  .venv\Scripts\python -m pytest -v
  ```
- **Inspect synced `companymaster` rows in SQLite:**
  ```powershell
  .venv\Scripts\python -m sqlite3 data/companies.db "SELECT CompanyId, CompanyName, ShortName, GSTIN, City, pincode FROM companymaster;"
  ```

---

## 📘 Documentation

Full architecture diagrams, file-by-file module reference, API specification, and ERP integration guide are available in [`Company_IQ_Documentation.docx`](Company_IQ_Documentation.docx).
