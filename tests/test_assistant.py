"""Automated tests for validators, Master CSV deduplication, orchestrator disambiguation, and DB sync."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.models import CompanyCandidate
from app.services.csv_store import MasterCSVStore
from app.services.db_sync import sync_csv_to_db
from app.services.orchestrator import ChatOrchestrator
from app.utils.validators import (
    extract_address,
    extract_contact_and_post,
    extract_emails,
    extract_gstins,
    extract_msme,
    extract_pan,
    extract_phones,
    extract_pincodes,
    extract_website,
    infer_location_from_text,
    normalize_company_name,
    parse_multi_prompt_fallback,
    parse_prompt_fallback,
    verify_gstin_checksum,
)


class FakeWebLookup:
    """Deterministic stub simulating live web search and candidate enrichment."""

    def __init__(self, responses: dict[str, list[CompanyCandidate]]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    async def search_company(
        self, company_name: str, location: str
    ) -> tuple[list[CompanyCandidate], str]:
        self.calls.append((company_name, location))
        return self.responses.get(company_name.lower(), []), "fake_web"

    async def enrich_candidate(self, candidate: CompanyCandidate) -> CompanyCandidate:
        if not candidate.contact_number:
            candidate.contact_number = "+91 9822012345"
        if not candidate.contact_person:
            candidate.contact_person = "Ramesh Patil"
        return candidate


def test_validators_and_prompt_parsing() -> None:
    assert normalize_company_name("Acme Precision Pvt. Ltd.") == "acme precision"
    assert normalize_company_name("Acme Precision Private Limited") == "acme precision"

    assert parse_prompt_fallback("Find GST and contact for Tata Motors in Pune") == (
        "Tata Motors",
        "Pune",
    )
    assert parse_prompt_fallback("Infosys Limited, Bengaluru") == ("Infosys Limited", "Bengaluru")
    assert parse_prompt_fallback("Tata motors pune") == ("Tata motors", "pune")
    assert parse_prompt_fallback("ABC chemicals pvt ltd") == ("ABC chemicals pvt ltd", "")
    assert parse_prompt_fallback("vijay chat house") == ("vijay chat house", "")
    assert (
        infer_location_from_text(
            "VIJAY CHAT HOUSE", "23AAFFV8652G1Z0", address="75/5, BADA SARAFA, INDORE, Madhya Pradesh, 452001"
        )
        == "Indore"
    )
    comp_long, loc_long = parse_prompt_fallback(
        "Nestlé India's head office (Nestle House) is located at Jacaranda Marg, 'M' Block, DLF Phase II, Gurugram, Haryana 122002"
    )
    assert comp_long == "Nestlé India"
    assert "Gurugram" in loc_long and "122002" in loc_long

    # 27AAACT2727Q1ZW is a well-formed valid GSTIN checksum format test
    sample_text = "Address: Plot No. 24/2, Rajiv Gandhi Infotech Park, Hinjewadi, Pune 411057 GSTIN: 27AAACT2727Q1ZW, Mobile +91 98220-11223"
    assert verify_gstin_checksum("27AAACT2727Q1ZW") is True
    assert extract_gstins(sample_text) == ["27AAACT2727Q1ZW"]
    assert extract_pincodes(sample_text) == ["411057"]
    assert extract_phones(sample_text) == ["+91 9822011223"]
    assert "Hinjewadi, Pune" in extract_address(sample_text, "Pune", "411057")

    # Reject GSTIN/SEO snippet noise and extract clean structured table addresses
    noisy = "EasyleadzGST Number of Chai Sutta Bar Trading Private Limited in ...GST Number for CHAI SUTTA BAR is 02AASFC3190R1ZW 452001"
    assert extract_address(noisy, "indore", "452001") == ""

    from bs4 import BeautifulSoup
    from app.services.web_lookup import _extract_structured_lines

    html = """
    <table>
      <tr><th>Particulars</th><th>Details</th></tr>
      <tr><td>GST Number (GSTIN)</td><td>23AAHCC3741Q1ZE</td></tr>
      <tr><td>Business Name</td><td>CHAI SUTTA BAR PRIVATE LIMITED</td></tr>
      <tr><td>Address</td><td>SILVER ARC PLAZA 405 407 4TH FLOOR ZANZEERWALA SQUARE Inodre Madhya Pradesh</td></tr>
      <tr><td>Pincode</td><td>452001</td></tr>
    </table>
    """
    structured = _extract_structured_lines(BeautifulSoup(html, "html.parser"))
    assert (
        extract_address(structured, "indore", "452001")
        == "SILVER ARC PLAZA 405 407 4TH FLOOR ZANZEERWALA SQUARE Inodre Madhya Pradesh"
    )

    # Verify PAN, MSME, contact person + post, genuine email, and website (excluding directory portals)
    rich_text = (
        "Managing Director: Rajesh Sharma | Email: info@acmeengg.in | "
        "Support: help@knowyourgst.com | MSME: UDYAM-MH-26-0012345 | "
        "Website: https://www.acmeengg.in"
    )
    assert extract_pan(rich_text, "27AAACT2727Q1ZW") == "AAACT2727Q"
    assert extract_msme(rich_text) == "UDYAM-MH-26-0012345"
    assert extract_contact_and_post(rich_text) == ("Rajesh Sharma", "Managing Director")
    assert extract_emails(rich_text) == ["info@acmeengg.in"]
    assert extract_website(rich_text, ["https://www.knowyourgst.com/abc"], company_name="Acme Engineering") == "https://www.acmeengg.in"
    assert extract_website("", ["https://www.knowyourgst.com/abc"], company_name="Acme Engineering") == ""
    assert extract_website("", ["https://randomindoreblog.com/vijay-chat-house"], company_name="Vijay Chat House") == ""
    assert extract_website("", ["https://piceapp.com/vijay"], company_name="Vijay Chat House") == ""
    assert extract_website("", ["https://www.infosys.com/about"], company_name="Infosys Limited") == "https://www.infosys.com"
    assert extract_website("", ["https://www.chaisuttabarindia.com/franchise"], company_name="Chai Sutta Bar Private Limited") == "https://www.chaisuttabarindia.com"

    # Strict domain ownership: accept exact/multi-word matches & email/bare domains; reject lookalikes & webmail
    assert extract_website("Contact mohit@renukasoftec.com", [], company_name="Renuka Softec") == "https://renukasoftec.com"
    assert extract_website("Visit renukasoftec.com", [], company_name="M/S RENUKA SOFTTEC") == "https://renukasoftec.com"
    assert extract_website("Website: https://renukaengg.in", ["https://renukagroup.com"], company_name="Renuka Softec") == ""
    assert extract_website("Email: sales@gmail.com", ["https://yashvardhanbuilders.com"], company_name="Yash Technologies") == ""

    # Flexible multi-company prompts (with or without cities, typos, numbered lists)
    assert parse_multi_prompt_fallback("TCS pune , TCS Ahemdabad") == [("TCS", "pune"), ("TCS", "Ahmedabad")]
    assert parse_multi_prompt_fallback("Infosys Limited, Pune") == [("Infosys Limited", "Pune")]
    assert parse_multi_prompt_fallback("Infosys, TCS, Wipro") == [("Infosys", ""), ("TCS", ""), ("Wipro", "")]
    assert parse_multi_prompt_fallback("1. Infosys Pune\n2. Wipro Bengaluru\n3. Nestle India") == [
        ("Infosys", "Pune"),
        ("Wipro", "Bengaluru"),
        ("Nestle India", ""),
    ]


def test_csv_deduplication(tmp_path: Path) -> None:
    store = MasterCSVStore(tmp_path / "master.csv")

    rec1, ins1 = store.append_if_new(
        company_name="Renuka Tools Pvt Ltd",
        location="Pune",
        pincode="411018",
        gstin="27AAACT2727Q1ZW",
        contact_person="Anita Deshmukh",
        contact_number="+91 9822011111",
    )
    assert ins1 is True

    # Same company with slightly different suffix / same GSTIN should NOT append duplicate
    rec2, ins2 = store.append_if_new(
        company_name="Renuka Tools Private Limited",
        location="Pune",
        pincode="411018",
        gstin="27AAACT2727Q1ZW",
    )
    assert ins2 is False
    assert rec2.company_id == rec1.company_id
    assert len(store.list_all()) == 1


@pytest.mark.asyncio
async def test_orchestrator_disambiguation_and_cache_hit(tmp_path: Path) -> None:
    store = MasterCSVStore(tmp_path / "master.csv")
    fake_web = FakeWebLookup(
        {
            "shree ganesh enterprises": [
                CompanyCandidate(
                    company_name="Shree Ganesh Enterprises (Chakan)",
                    location="Pune",
                    pincode="410501",
                    gstin="27AAAAA0000A1Z5",
                ),
                CompanyCandidate(
                    company_name="Shree Ganesh Enterprises (Pimpri)",
                    location="Pune",
                    pincode="411018",
                    gstin="27AAACT2727Q1ZW",
                ),
            ]
        }
    )
    bot = ChatOrchestrator(csv_store=store, web_lookup=fake_web)  # type: ignore[arg-type]

    # Step 1: Multiple matches -> asks user to choose
    res1 = await bot.handle_message("s1", "Find GST for Shree Ganesh Enterprises in Pune")
    assert res1.status == "disambiguate"
    assert len(res1.candidates) == 2

    # Step 2: User selects option 2 -> shows details & asks Save/Cancel before saving to CSV
    res2 = await bot.handle_message("s1", "2")
    assert res2.status == "confirm_save"
    assert res2.csv_saved is False
    assert res2.save_id
    assert res2.company is not None
    assert res2.company.gstin == "27AAACT2727Q1ZW"
    assert res2.company.contact_person == "Ramesh Patil"
    assert len(store.list_all()) == 0

    # Confirm Save -> actually writes 1 row to Master CSV
    res2_save = await bot.handle_message("s1", "save")
    assert res2_save.status == "found_web"
    assert res2_save.csv_saved is True
    assert len(store.list_all()) == 1

    # Step 3: Asking again for that selected company hits Master CSV without calling web search again
    calls_before = len(fake_web.calls)
    res3 = await bot.handle_message("s2", "Shree Ganesh Enterprises Pimpri, Pune")
    assert res3.status == "found_cache"
    assert res3.csv_saved is False
    assert len(fake_web.calls) == calls_before
    assert len(store.list_all()) == 1

    # Step 4: Asking for a specific field (address/phone) without repeating city or via follow-up
    store.update_record(res3.company.company_id, {"address": "MIDC Pimpri, Pune 411018"})  # type: ignore[union-attr]
    res4 = await bot.handle_message("s3", "What is the address of Shree Ganesh Enterprises?")
    assert res4.status == "found_cache"
    assert res4.company is not None
    assert res4.company.address == "MIDC Pimpri, Pune 411018"

    res5 = await bot.handle_message("s3", "What is its phone number?")
    assert res5.status == "found_cache"
    assert res5.company is not None

    # Step 5: General CSV & GSTIN questions
    inv = await bot.handle_message("s3", "How many companies are stored in CSV?")
    assert inv.status == "general"
    assert "1 companies" in inv.reply or "1" in inv.reply

    gen = await bot.handle_message("s3", "What is GSTIN?")
    assert gen.status == "general"
    assert "15-character" in gen.reply


@pytest.mark.asyncio
async def test_multi_outlet_disambiguation_and_separate_storage(tmp_path: Path) -> None:
    store = MasterCSVStore(tmp_path / "outlets.csv")
    fake_web = FakeWebLookup(
        {
            "dominos": [
                CompanyCandidate(
                    company_name="Domino's Pizza (Airport Road)",
                    location="Indore",
                    address="Shop S-1, Block A, Airport Road, Indore",
                    pincode="452005",
                    gstin="23AAACJ5555A1Z1",
                ),
                CompanyCandidate(
                    company_name="Domino's Pizza (Vijay Nagar)",
                    location="Indore",
                    address="GF 32, Meghdoot Park, Vijay Nagar, Indore",
                    pincode="452010",
                    gstin="23AAACJ5555A1Z1",
                ),
                CompanyCandidate(
                    company_name="Domino's Pizza (Old Palasia)",
                    location="Indore",
                    address="G-5, Navneet Tower, Old Palasia, Indore",
                    pincode="452001",
                    gstin="23AAACJ5555A1Z1",
                ),
            ]
        }
    )
    bot = ChatOrchestrator(csv_store=store, web_lookup=fake_web)  # type: ignore[arg-type]

    # Ask broad query "dominos indore" -> shows all 3 outlets as options
    res1 = await bot.handle_message("d1", "dominos indore")
    assert res1.status == "disambiguate"
    assert len(res1.candidates) == 3

    # Select outlet 2 (Vijay Nagar) -> confirm Save
    res2 = await bot.handle_message("d1", "2")
    assert res2.status == "confirm_save"
    assert len(store.list_all()) == 0
    res2_save = await bot.handle_message("d1", "save")
    assert res2_save.status == "found_web"
    assert res2_save.csv_saved is True
    assert "Vijay Nagar" in res2_save.company.company_name  # type: ignore[union-attr]

    # Ask "dominos indore" again -> still lists all outlets so user can pick Airport Road too
    res3 = await bot.handle_message("d2", "dominos indore")
    assert res3.status == "disambiguate"
    assert len(res3.candidates) == 3

    # Select outlet 1 (Airport Road) -> confirm Save -> stored separately even though sharing state GSTIN
    res4 = await bot.handle_message("d2", "Airport Road")
    assert res4.status == "confirm_save"
    res4_save = await bot.handle_message("d2", "save")
    assert res4_save.status == "found_web"
    assert res4_save.csv_saved is True
    assert len(store.list_all()) == 2

    # SQLite sync preserves both outlets cleanly in companymaster
    db_res = sync_csv_to_db(store, tmp_path / "outlets.db")
    assert db_res["synced_rows"] == 2
    conn = sqlite3.connect(tmp_path / "outlets.db")
    db_rows = conn.execute(
        "SELECT CompanyId, ShortName, GSTIN, country FROM companymaster ORDER BY CompanyId"
    ).fetchall()
    conn.close()
    assert len(db_rows) == 2
    assert db_rows[0][0] == "00001"
    assert db_rows[1][0] == "00002"
    assert all(r[3] == "India" for r in db_rows)


@pytest.mark.asyncio
async def test_company_lookup_without_city_shows_city_options(tmp_path: Path) -> None:
    store = MasterCSVStore(tmp_path / "nocity.csv")
    fake_web = FakeWebLookup(
        {
            "nestle india": [
                CompanyCandidate(
                    company_name="Nestle India Limited",
                    location="Indore",
                    address="AB Road, Indore, Madhya Pradesh",
                    pincode="454773",
                    gstin="23AAACN0757G1ZT",
                ),
                CompanyCandidate(
                    company_name="Nestle India Limited",
                    location="Pune",
                    address="Chakan MIDC, Pune, Maharashtra",
                    pincode="410501",
                    gstin="27AAACN0757G1ZL",
                ),
                CompanyCandidate(
                    company_name="Nestle India Limited",
                    location="Gurugram",
                    address="Jacaranda Marg, DLF Phase II, Gurugram",
                    pincode="122002",
                    gstin="06AAACN0757G1ZH",
                ),
            ]
        }
    )
    bot = ChatOrchestrator(csv_store=store, web_lookup=fake_web)  # type: ignore[arg-type]

    # User provides only company name without city
    res1 = await bot.handle_message("c1", "Nestle India")
    assert res1.status == "disambiguate"
    assert len(res1.candidates) == 3

    # User selects by typing the city name "Pune" -> test Cancel does NOT save, then re-fetch & Save
    res2 = await bot.handle_message("c1", "Pune")
    assert res2.status == "confirm_save"
    assert res2.company is not None
    assert res2.company.location == "Pune"
    assert res2.company.gstin == "27AAACN0757G1ZL"
    assert len(store.list_all()) == 0

    res_cancel = await bot.handle_message("c1", "cancel")
    assert res_cancel.csv_saved is False
    assert len(store.list_all()) == 0

    # Re-ask and confirm Save -> stores in CSV
    await bot.handle_message("c2", "Nestle India")
    res_pick = await bot.handle_message("c2", "Pune")
    assert res_pick.status == "confirm_save"
    res_save = await bot.handle_message("c2", "save")
    assert res_save.status == "found_web"
    assert res_save.csv_saved is True
    assert len(store.list_all()) == 1


def test_sync_csv_to_sqlite(tmp_path: Path) -> None:
    store = MasterCSVStore(tmp_path / "master.csv")
    store.append_if_new(
        company_name="Apex Engineering",
        location="Nashik",
        state="Maharashtra",
        address="Plot 12, MIDC Satpur, Nashik",
        pincode="422010",
        gstin="27AABCU9603R1ZM",
        msme_no="UDYAM-MH-19-0009988",
        contact_person="Suresh Kulkarni",
        contact_post="Director",
        contact_number="+91 9823012345",
        email="contact@apexengg.in",
        website="https://www.apexengg.in",
    )
    db_path = tmp_path / "companies.db"
    res1 = sync_csv_to_db(store, db_path)
    res2 = sync_csv_to_db(store, db_path)
    assert res1["synced_rows"] == 1
    assert res2["synced_rows"] == 1

    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT CompanyId, CompanyName, ShortName, City, State, pincode, GSTIN, panno, MSMENO, WebURL, country, CreditTerm, Type_Dom_Exp FROM companymaster"
        ).fetchone()
        count = conn.execute("SELECT COUNT(*) FROM companymaster").fetchone()[0]
    finally:
        conn.close()
    assert count == 1
    assert row is not None
    cid, cname, sname, city, state, pin, gst, pan, msme, web, country, credit_term, dom_exp = row
    assert cid == "00001"
    assert cname == "Apex Engineering"
    assert len(sname) <= 4 and sname.isupper()
    assert city == "Nashik"
    assert state == "Maharashtra"
    assert pin == "422010"
    assert gst == "27AABCU9603R1ZM"
    assert pan == "AABCU9603R"
    assert msme == "UDYAM-MH-19-0009988"
    assert web == "https://www.apexengg.in"
    assert country == "India"
    assert credit_term == "With GST Input"
    assert dom_exp == "Domestic"


def test_fastapi_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    import app.main as main_mod

    temp_store = MasterCSVStore(tmp_path / "api_master.csv")
    monkeypatch.setattr(main_mod, "csv_store", temp_store)
    monkeypatch.setattr(main_mod.orchestrator, "csv_store", temp_store)
    monkeypatch.setattr(main_mod.settings, "master_csv_path", tmp_path / "api_master.csv")
    monkeypatch.setattr(main_mod.settings, "sqlite_db_path", tmp_path / "api_companies.db")

    client = TestClient(main_mod.app)
    assert client.get("/").status_code == 200
    companies_resp = client.get("/api/companies")
    assert companies_resp.status_code == 200
    assert companies_resp.json()["count"] == 0
    assert client.get("/api/settings").status_code == 200
    sync_resp = client.post("/api/sync-db")
    assert sync_resp.status_code == 200
    assert sync_resp.json()["synced_rows"] == 0

    # Test manual create, edit/save (e.g. adding address), and delete on CSV
    create_resp = client.post(
        "/api/companies",
        json={
            "company_name": "Demo Works Pvt Ltd",
            "location": "Pune",
            "address": "",
            "pincode": "411001",
            "gstin": "27AAACT2727Q1ZW",
        },
    )
    assert create_resp.status_code == 200
    cid = create_resp.json()["record"]["company_id"]

    update_resp = client.put(
        f"/api/companies/{cid}",
        json={
            "company_name": "Demo Works Pvt Ltd",
            "location": "Pune",
            "address": "Plot 45, MG Road, Pune",
            "pincode": "411001",
            "gstin": "27AAACT2727Q1ZW",
            "contact_person": "Rohan Joshi",
            "contact_number": "+91 9822011122",
        },
    )
    assert update_resp.status_code == 200
    assert update_resp.json()["record"]["address"] == "Plot 45, MG Road, Pune"

    del_resp = client.delete(f"/api/companies/{cid}")
    assert del_resp.status_code == 200
    assert client.get("/api/companies").json()["count"] == 0


@pytest.mark.asyncio
async def test_multi_company_prompt_and_file_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    from fastapi.testclient import TestClient
    from openpyxl import Workbook
    import app.main as main_mod
    from app.services.file_parser import parse_csv_bytes, parse_excel_bytes

    temp_store = MasterCSVStore(tmp_path / "batch_master.csv")
    fake_web = FakeWebLookup(
        {
            "tcs": [
                CompanyCandidate(
                    company_name="Tata Consultancy Services Limited",
                    location="Pune",
                    state="Maharashtra",
                    address="Hinjewadi Phase 3, Pune",
                    pincode="411057",
                    gstin="27AAACT2727Q1ZW",
                )
            ],
            "infosys": [
                CompanyCandidate(
                    company_name="Infosys Limited",
                    location="Bengaluru",
                    state="Karnataka",
                    address="Electronics City, Bengaluru",
                    pincode="560100",
                    gstin="29AAACI4798L1ZU",
                )
            ],
        }
    )

    # 1. Batch prompt in chat ("TCS pune , Infosys Bengaluru") -> holds for Save/Cancel confirmation
    bot = ChatOrchestrator(csv_store=temp_store, web_lookup=fake_web)  # type: ignore[arg-type]
    batch_resp = await bot.handle_message("b1", "TCS pune , Infosys Bengaluru")
    assert batch_resp.status == "batch"
    assert len(batch_resp.batch_results) == 2
    assert all(it.status == "confirm_save" and it.save_id for it in batch_resp.batch_results)
    assert len(temp_store.list_all()) == 0

    # Confirm Save via /api/confirm-save -> writes both to CSV
    monkeypatch.setattr(main_mod, "csv_store", temp_store)
    monkeypatch.setattr(main_mod.orchestrator, "csv_store", temp_store)
    monkeypatch.setattr(main_mod.orchestrator, "web_lookup", fake_web)
    client = TestClient(main_mod.app)

    save_ids = [it.save_id for it in batch_resp.batch_results]
    main_mod.orchestrator.pending_saves.update(bot.pending_saves)
    confirm_resp = client.post(
        "/api/confirm-save",
        json={"session_id": "b1", "save_ids": save_ids, "action": "save"},
    )
    assert confirm_resp.status_code == 200
    assert confirm_resp.json()["csv_saved"] is True
    assert len(temp_store.list_all()) == 2

    # 2. CSV & Excel upload parsers + /api/upload-lookup endpoint
    csv_bytes = b"Company Name,City\nTCS,Pune\nInfosys,Bengaluru\n"
    assert parse_csv_bytes(csv_bytes) == [("TCS", "Pune"), ("Infosys", "Bengaluru")]

    wb = Workbook()
    ws = wb.active
    ws.append(["Company", "City"])
    ws.append(["TCS", "Pune"])
    ws.append(["Infosys", "Bengaluru"])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)
    xlsx_bytes = xlsx_buf.getvalue()
    assert parse_excel_bytes(xlsx_bytes) == [("TCS", "Pune"), ("Infosys", "Bengaluru")]

    up_resp = client.post(
        "/api/upload-lookup",
        data={"session_id": "up1"},
        files={"file": ("companies.xlsx", xlsx_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["status"] == "batch"
    assert len(up_resp.json()["batch_results"]) == 2
    # Already cached in Master CSV -> no duplicate rows added
    assert len(temp_store.list_all()) == 2


def test_direct_gstin_extraction_and_portal_parsing() -> None:
    """Direct 15-char GSTIN queries extract real company names & never return GSTIN as company_name."""
    from app.services.web_lookup import WebLookupService
    from app.utils.validators import parse_multi_prompt_fallback, parse_prompt_fallback

    assert parse_prompt_fallback("23AAACJ5347C1Z1") == ("23AAACJ5347C1Z1", "")
    assert parse_prompt_fallback("Find GST details for 23AAACJ1625K1ZV") == ("23AAACJ1625K1ZV", "")
    assert parse_multi_prompt_fallback("23AAACJ1625K1ZV, 23AAACJ5347C1Z1") == [
        ("23AAACJ1625K1ZV", ""),
        ("23AAACJ5347C1Z1", ""),
    ]

    svc = WebLookupService()
    docs = [
        {
            "title": "GSTIN 23AAACJ5347C1Z1",
            "url": "https://gstserver.com/gst/23AAACJ5347C1Z1/",
            "snippet": "",
            "page_text": (
                "Name: JAKSONS LTD\n"
                "GST Number: 23AAACJ5347C1Z1\n"
                "State: Madhya Pradesh\n"
                "PAN: AAACJ5347C\n"
                "Filing Status: Visit Department Website\n"
            ),
        },
        {
            "title": "Jaksons Ltd - 23AAACJ5347C1Z1 - Madhya Pradesh - Know Your GST",
            "url": "https://www.knowyourgst.com/gst-number-search/jaksons-ltd-23AAACJ5347C1Z1/",
            "snippet": "GST number of Jaksons Ltd is 23AAACJ5347C1Z1 registered in Indore, Madhya Pradesh 452001.",
            "page_text": (
                "Business Name: Jakson Limited\n"
                "Address: 12 AB Road, Vijay Nagar, Indore, Madhya Pradesh 452001\n"
                "GSTIN: 23AAACJ5347C1Z1\n"
                "Note: Affiliate GSTIN 23AAACJ1625K1ZV\n"
            ),
        },
    ]
    cands = svc._extract_deterministic(
        "23AAACJ5347C1Z1", "", "Madhya Pradesh", "23", docs, target_gstin="23AAACJ5347C1Z1"
    )
    assert len(cands) == 1
    assert cands[0].gstin == "23AAACJ5347C1Z1"
    assert cands[0].pan_no == "AAACJ5347C"
    assert cands[0].company_name in {"JAKSONS LTD", "Jakson Limited"}
    assert cands[0].location == "Indore"
    assert cands[0].state == "Madhya Pradesh"
    assert cands[0].pincode == "452001"

    # Blank/invalid gstserver template must be rejected (no "Finding" ghost name), while valid portal succeeds
    kalp_docs = [
        {
            "title": "GSTIN 23AAHCK0077F1ZU",
            "url": "https://gstserver.com/gst/23AAHCK0077F1ZU/",
            "snippet": "",
            "page_text": (
                "Type of Taxpayer: Invalid\n"
                "Checksum Status: Invalid Length or Format\n"
                "Tax Payer Name\n"
                "Finding GST Number and validating it gives benefits 450001\n"
            ),
        },
        {
            "title": "KALPVRIKSHA EDUCATION INSTITUTE PRIVATE LIMITED | GST: 23AAHCK0077F1ZU",
            "url": "https://gst.iadv.io/KALPVRIKSHA-EDUCATION-INSTITUTE-PRIVATE-LIMITED-23AAHCK0077F1ZU/",
            "snippet": "View GST details of KALPVRIKSHA EDUCATION INSTITUTE PRIVATE LIMITED (GST: 23AAHCK0077F1ZU)",
            "page_text": (
                "GST Number: 23AAHCK0077F1ZU\n"
                "Business Name: KALPVRIKSHA EDUCATION INSTITUTE PRIVATE LIMITED ℹ︎\n"
                "PAN Number: AAHCK0077F ℹ︎\n"
                "State: Madhya Pradesh\n"
                "Registered Address: PLOT NO. 12 - C, RATLAM KOTHI, GEETA BHAWAN, Indore, Madhya Pradesh, 452001 Show Additional Addresses\n"
            ),
        },
    ]
    kalp_cands = svc._extract_deterministic(
        "23AAHCK0077F1ZU", "", "Madhya Pradesh", "23", kalp_docs, target_gstin="23AAHCK0077F1ZU"
    )
    assert len(kalp_cands) == 1
    assert kalp_cands[0].company_name == "KALPVRIKSHA EDUCATION INSTITUTE PRIVATE LIMITED"
    assert kalp_cands[0].location == "Indore"
    assert kalp_cands[0].pincode == "452001"
    assert "PLOT NO. 12 - C, RATLAM KOTHI, GEETA BHAWAN" in kalp_cands[0].address
    assert "Show Additional Addresses" not in kalp_cands[0].address

    # Proprietorship GSTIN must prefer Trade Name (firm/store name) over proprietor personal Legal Name
    prop_docs = [
        {
            "title": "GSTIN 23AHCPS4386C1ZG",
            "url": "https://piceapp.com/gst-number-search/23AHCPS4386C1ZG/",
            "snippet": "",
            "page_text": (
                "GST Number for M/S SINGHAL STORES is 23AHCPS4386C1ZG\n"
                "Legal Name Of Business\nRAJ NARAYAN SINGHAL\n"
                "Trade Name\nM/S SINGHAL STORES\n"
                "Constitution Of Business\nPROPRIETORSHIP\n"
                "Principal place of Business\n50, USHAGANJ, CHHAWANI MAIN ROAD, Indore, Madhya Pradesh, 452001\n"
            ),
        },
        {
            "title": "GSTIN 23AHCPS4386C1ZG",
            "url": "https://razorpay.com/gst-number-search/23AHCPS4386C1ZG/",
            "snippet": "",
            "page_text": (
                "GST Number of RAJ NARAYAN SINGHAL is 23AHCPS4386C1ZG\n"
                "Constitution of Business\nProprietorship\n"
            ),
        },
    ]
    prop_cands = svc._extract_deterministic(
        "23AHCPS4386C1ZG", "", "Madhya Pradesh", "23", prop_docs, target_gstin="23AHCPS4386C1ZG"
    )
    assert len(prop_cands) == 1
    assert prop_cands[0].company_name == "M/S SINGHAL STORES"
    assert prop_cands[0].contact_person == "Raj Narayan Singhal"
    assert prop_cands[0].contact_post == "Proprietor"
    assert prop_cands[0].location == "Indore"
    assert prop_cands[0].pincode == "452001"


@pytest.mark.asyncio
async def test_direct_gstin_orchestrator_cache_and_save(tmp_path: Path) -> None:
    """Direct GSTIN lookup prompts confirm_save, persists on Save, and hits CSV cache on repeat."""
    store = MasterCSVStore(tmp_path / "master.csv")
    web_calls = 0

    class FakeGSTWeb:
        async def search_company(self, company_name: str, location: str):
            nonlocal web_calls
            web_calls += 1
            return (
                [
                    CompanyCandidate(
                        company_name="JAKSON ENGINEERS LIMITED",
                        location="Indore",
                        state="Madhya Pradesh",
                        address="Plot 4, Sector A, Sanwer Road, Indore",
                        pincode="452015",
                        gstin="23AAACJ1625K1ZV",
                        pan_no="AAACJ1625K",
                    )
                ],
                "duckduckgo",
            )

        async def enrich_candidate(self, candidate: CompanyCandidate) -> CompanyCandidate:
            return candidate

    bot = ChatOrchestrator(csv_store=store, web_lookup=FakeGSTWeb())  # type: ignore[arg-type]

    # 1. Live lookup by GSTIN
    res1 = await bot.handle_message("gst1", "23AAACJ1625K1ZV")
    assert res1.status == "confirm_save"
    assert res1.company is not None
    assert res1.company.company_name == "JAKSON ENGINEERS LIMITED"
    assert res1.company.gstin == "23AAACJ1625K1ZV"
    assert web_calls == 1

    # 2. Save confirmation
    res_save = await bot.handle_message("gst1", "save")
    assert res_save.csv_saved is True
    assert len(store.find_by_gstin("23AAACJ1625K1ZV")) == 1

    # 3. Repeat GSTIN lookup hits Master CSV cache without calling web search again
    res2 = await bot.handle_message("gst2", "23AAACJ1625K1ZV")
    assert res2.status == "found_cache"
    assert res2.search_provider == "master_csv"
    assert res2.company is not None
    assert res2.company.company_name == "JAKSON ENGINEERS LIMITED"
    assert web_calls == 1


@pytest.mark.asyncio
async def test_footer_preserved_for_official_website() -> None:
    """Official company sites keep <footer> emails/phones/mailto links, while directories strip footer."""
    import httpx
    from app.services.web_lookup import fetch_page_text

    html = (
        "<html><body><main><h1>Renuka Softec</h1></main>"
        "<footer><p>Ph: +91-9425900946</p>"
        "<a href='mailto:manish@renukasoftec.com'>Email Us</a>"
        "<p>Address: 514, President Tower, Indore, Madhya Pradesh 452001</p></footer>"
        "</body></html>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, text=html)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        official_txt = await fetch_page_text(client, "https://renukasoftec.com")
        dir_txt = await fetch_page_text(client, "https://www.knowyourgst.com/renuka")

    assert "manish@renukasoftec.com" in official_txt
    assert "+91-9425900946" in official_txt
    assert "manish@renukasoftec.com" not in dir_txt
    assert extract_emails(official_txt) == ["manish@renukasoftec.com"]
    assert extract_phones(official_txt) == ["+91 9425900946"]

    # Long e-commerce page (>16KB body) must keep BOTH <header> email and bottom <footer> phones
    filler = "<p>Uniform shirt school collection item</p>" * 420
    long_html = (
        "<html><body>"
        "<header><span>For Support akashuniforms@gmail.com</span></header>"
        f"<main>{filler}</main>"
        "<footer><p>Mobile No. - 6261088181</p><p>Mobile No. - 9685609500</p></footer>"
        "</body></html>"
    )
    long_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/html"}, text=long_html)
    )
    async with httpx.AsyncClient(transport=long_transport) as client:
        long_txt = await fetch_page_text(client, "https://akashuniforms.com")

    assert extract_emails(long_txt) == ["akashuniforms@gmail.com"]
    assert extract_phones(long_txt) == ["+91 6261088181", "+91 9685609500"]

    # Schema.org JSON-LD contacts must be preserved even when <script> tags are decomposed
    jsonld_html = (
        '<html><head><script type="application/ld+json">'
        '{"@type":"LocalBusiness","name":"Sample Corp","telephone":"+91-731-4001234",'
        '"email":"contact@samplecorp.in","address":{"streetAddress":"12 MG Road",'
        '"addressLocality":"Indore","postalCode":"452001"}}'
        "</script></head><body><p>Welcome</p></body></html>"
    )
    jsonld_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/html"}, text=jsonld_html)
    )
    async with httpx.AsyncClient(transport=jsonld_transport) as client:
        jsonld_txt = await fetch_page_text(client, "https://samplecorp.in")
    assert extract_emails(jsonld_txt) == ["contact@samplecorp.in"]
    assert "731-4001234" in "".join(extract_phones(jsonld_txt))
    assert extract_pincodes(jsonld_txt) == ["452001"]



