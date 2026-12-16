"""Sync Master CSV records into the formalized `companymaster` table in SQLite."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from app.services.csv_store import MasterCSVStore
from app.utils.validators import GST_STATE_CODE_MAP, infer_state_from_location

SCHEMA_FILE = Path(__file__).resolve().parent.parent.parent / "schema.sql"


def _generate_short_name(company_name: str, used_short_names: set[str]) -> str:
    """Auto-generate a unique <=4 character uppercase ShortName from company_name."""
    cleaned = re.sub(
        r"\b(?:m/s|ms|pvt|private|ltd|limited|llp|inc|corp|co)\b",
        " ",
        company_name,
        flags=re.IGNORECASE,
    )
    tokens = [re.sub(r"[^A-Za-z0-9]", "", t).upper() for t in cleaned.split()]
    tokens = [t for t in tokens if t]

    if not tokens:
        base = "COMP"
    elif len(tokens[0]) >= 4:
        base = tokens[0][:4]
    else:
        joined = "".join(tokens)
        base = joined[:4] if len(joined) >= 2 else (joined + "XXXX")[:4]

    candidate = base[:4]
    if candidate not in used_short_names:
        used_short_names.add(candidate)
        return candidate

    prefix = candidate[:3]
    for suffix in "23456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        alt = f"{prefix}{suffix}"[:4]
        if alt not in used_short_names:
            used_short_names.add(alt)
            return alt

    used_short_names.add(candidate)
    return candidate


def _format_adatetime(iso_ts: str) -> str:
    """Format ISO timestamp as SQLite/MySQL 'YYYY-MM-DD HH:MM:SS'."""
    if not iso_ts:
        return ""
    return iso_ts.replace("T", " ")[:19]


def _derive_state(location: str, gstin: str) -> str:
    state_name, _ = infer_state_from_location(location)
    if state_name:
        return state_name
    code = gstin.strip()[:2]
    return GST_STATE_CODE_MAP.get(code, "")


def _derive_pan(gstin: str) -> str:
    code = gstin.strip().upper()
    return code[2:12] if len(code) == 15 else ""


def sync_csv_to_db(csv_store: MasterCSVStore, db_path: Path) -> dict[str, int]:
    """
    Load all records from master_companies.csv into the formalized `companymaster` table.
    Auto-generates CompanyId (00001, 00002, ...) and 4-char ShortName, defaults country='India',
    and leaves unprovided columns at schema defaults / blank.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Process oldest-first so CompanyId assignment stays stable as new rows are appended
    records = list(reversed(csv_store.list_all()))

    conn = sqlite3.connect(db_path)
    try:
        # Remove legacy `companies` table if upgrading from old schema
        conn.execute("DROP TABLE IF EXISTS companies")
        schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
        conn.executescript(schema_sql)

        # Preserve existing CompanyId and ShortName assignments for already-synced rows
        existing_rows = conn.execute(
            "SELECT CompanyId, CompanyName, ShortName, City, pincode, GSTIN FROM companymaster"
        ).fetchall()
        existing_by_key: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        used_ids: set[str] = set()
        used_shorts: set[str] = set()
        max_seq = 0

        for cid, cname, sname, city, pin, gst in existing_rows:
            used_ids.add(cid)
            if sname:
                used_shorts.add(sname.upper())
            if cid.isdigit():
                max_seq = max(max_seq, int(cid))
            existing_by_key[(cname.strip().lower(), city.strip().lower(), pin.strip(), gst.strip().upper())] = (
                cid,
                sname,
            )

        def next_company_id() -> str:
            nonlocal max_seq
            while True:
                max_seq += 1
                candidate = f"{max_seq:05d}"
                if candidate not in used_ids:
                    used_ids.add(candidate)
                    return candidate

        synced = 0
        for rec in records:
            cname = rec.company_name.strip()[:100]
            city = rec.location.strip()[:500]
            pin = rec.pincode.strip()[:50]
            gst = rec.gstin.strip().upper()[:15]
            key = (cname.lower(), city.lower(), pin, gst)

            if key in existing_by_key:
                company_id, short_name = existing_by_key[key]
            else:
                company_id = next_company_id()
                short_name = _generate_short_name(cname, used_shorts)
                existing_by_key[key] = (company_id, short_name)

            state = rec.state.strip()[:100] or _derive_state(city, gst)[:100]
            panno = rec.pan_no.strip().upper()[:100] or _derive_pan(gst)[:100]
            msmeno = rec.msme_no.strip().upper()[:100]
            weburl = rec.website.strip()[:50] or None
            remarks_parts = []
            if rec.contact_post.strip():
                remarks_parts.append(f"Post: {rec.contact_post.strip()}")
            if rec.email.strip():
                remarks_parts.append(f"Email: {rec.email.strip()}")
            remarks = "; ".join(remarks_parts) or None
            address = rec.address.strip()[:500]
            contactno = rec.contact_number.strip()[:100]
            contactperson = rec.contact_person.strip()[:100]
            adatetime = _format_adatetime(rec.fetched_at) or None

            conn.execute(
                """
                INSERT INTO companymaster (
                    CompanyId, CompanyName, ShortName, WebURL, Remarks, ADateTime,
                    GSTIN, Address, City, State, pincode,
                    contactno, contactperson, panno, country, MSMENO
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'India', ?)
                ON CONFLICT(CompanyId) DO UPDATE SET
                    CompanyName = excluded.CompanyName,
                    ShortName = excluded.ShortName,
                    WebURL = COALESCE(excluded.WebURL, companymaster.WebURL),
                    Remarks = COALESCE(excluded.Remarks, companymaster.Remarks),
                    ADateTime = COALESCE(excluded.ADateTime, companymaster.ADateTime),
                    GSTIN = excluded.GSTIN,
                    Address = excluded.Address,
                    City = excluded.City,
                    State = excluded.State,
                    pincode = excluded.pincode,
                    contactno = excluded.contactno,
                    contactperson = excluded.contactperson,
                    panno = excluded.panno,
                    country = 'India',
                    MSMENO = excluded.MSMENO
                """,
                (
                    company_id,
                    cname,
                    short_name,
                    weburl,
                    remarks,
                    adatetime,
                    gst,
                    address,
                    city,
                    state,
                    pin,
                    contactno,
                    contactperson,
                    panno,
                    msmeno,
                ),
            )
            synced += 1
        conn.commit()
    finally:
        conn.close()

    return {"csv_rows": len(records), "synced_rows": synced}
