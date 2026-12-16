"""Thread/process-safe Master CSV store with normalization and deduplication."""

from __future__ import annotations

import csv
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from filelock import FileLock
from rapidfuzz import fuzz

from app.models import CompanyRecord
from app.utils.validators import normalize_company_name, normalize_location

CSV_HEADERS = [
    "company_id",
    "company_name",
    "normalized_name",
    "location",
    "state",
    "address",
    "pincode",
    "gstin",
    "pan_no",
    "msme_no",
    "contact_person",
    "contact_post",
    "contact_number",
    "email",
    "website",
    "source_url",
    "fetched_at",
]


class MasterCSVStore:
    """Manages reading, searching, and deduplicated appending to master_companies.csv."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = Path(csv_path)
        self.lock_path = Path(f"{self.csv_path}.lock")
        self._ensure_file()

    def _ensure_file(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(self.lock_path):
            if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
                with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
                    writer.writeheader()
                return

            # Migrate existing CSV files cleanly if new columns (e.g. 'address') were added
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_fields = list(reader.fieldnames or [])
                if existing_fields != CSV_HEADERS:
                    rows = list(reader)
                else:
                    rows = None

            if rows is not None:
                with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({h: row.get(h, "") for h in CSV_HEADERS})

    def list_all(self) -> list[CompanyRecord]:
        """Return all stored company records, newest first."""
        self._ensure_file()
        with FileLock(self.lock_path):
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = [CompanyRecord(**row) for row in reader if row.get("company_name")]
        return list(reversed(rows))

    def find_matches(
        self, company_name: str, location: str, threshold: int = 88
    ) -> list[CompanyRecord]:
        """
        Check Master CSV for existing records matching company_name + location.
        Returns exact matches first, otherwise fuzzy matches above threshold.
        """
        target_name = normalize_company_name(company_name)
        target_loc = normalize_location(location)
        if not target_name:
            return []

        records = self.list_all()
        exact_matches: list[CompanyRecord] = []
        fuzzy_matches: list[CompanyRecord] = []

        for rec in records:
            rec_name = rec.normalized_name or normalize_company_name(rec.company_name)
            rec_loc = normalize_location(rec.location)
            loc_match = (
                not target_loc
                or target_loc in rec_loc
                or rec_loc in target_loc
                or fuzz.token_set_ratio(target_loc, rec_loc) >= 85
            )
            if not loc_match:
                continue

            if rec_name == target_name:
                exact_matches.append(rec)
            elif (
                fuzz.token_sort_ratio(target_name, rec_name) >= threshold
                or (len(target_name) >= 5 and fuzz.token_set_ratio(target_name, rec_name) >= 95)
            ):
                fuzzy_matches.append(rec)

        return exact_matches if exact_matches else fuzzy_matches

    def find_by_gstin(self, gstin: str) -> list[CompanyRecord]:
        """Return existing Master CSV records matching a 15-character GSTIN."""
        target = gstin.strip().upper()
        if not target:
            return []
        return [rec for rec in self.list_all() if (rec.gstin or "").strip().upper() == target]

    def find_duplicate(
        self,
        company_name: str,
        location: str,
        address: str = "",
        pincode: str = "",
        gstin: str = "",
    ) -> Optional[CompanyRecord]:
        """Check whether this exact company/outlet is already stored in Master CSV."""
        self._ensure_file()
        with FileLock(self.lock_path):
            return self._find_duplicate_unlocked(
                company_name=company_name,
                location=location,
                address=address,
                pincode=pincode,
                gstin=gstin,
            )

    def _write_rows_unlocked(self, rows: list[CompanyRecord]) -> None:
        """Rewrite Master CSV atomically while FileLock is held."""
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()
            for row in rows:
                writer.writerow(row.model_dump())

    def update_record(self, company_id: str, updates: dict[str, str]) -> Optional[CompanyRecord]:
        """
        Update an existing company row by company_id and save back to Master CSV.
        Raises ValueError if the updated GSTIN conflicts with another stored row.
        """
        self._ensure_file()
        with FileLock(self.lock_path):
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = [CompanyRecord(**r) for r in csv.DictReader(f) if r.get("company_name")]

            target_idx = next((i for i, r in enumerate(rows) if r.company_id == company_id), None)
            if target_idx is None:
                return None

            current = rows[target_idx]
            new_name = updates.get("company_name", current.company_name).strip() or current.company_name
            new_loc = updates.get("location", current.location).strip() or current.location
            new_state = updates.get("state", current.state).strip()
            new_addr = updates.get("address", current.address).strip()
            new_pin = updates.get("pincode", current.pincode).strip()
            new_gstin = updates.get("gstin", current.gstin).strip().upper()
            new_pan = updates.get("pan_no", current.pan_no).strip().upper()
            if not new_pan and len(new_gstin) == 15:
                new_pan = new_gstin[2:12]

            if new_gstin:
                clean_new_addr = re.sub(r"[^a-z0-9\s]", " ", new_addr.lower()).strip()
                for i, other in enumerate(rows):
                    if i != target_idx and other.gstin.strip().upper() == new_gstin:
                        other_addr = re.sub(r"[^a-z0-9\s]", " ", other.address.lower()).strip()
                        addr_diff = bool(clean_new_addr and other_addr) and fuzz.token_set_ratio(clean_new_addr, other_addr) < 65
                        pin_diff = bool(new_pin and other.pincode.strip() and new_pin != other.pincode.strip())
                        if not addr_diff and not pin_diff:
                            raise ValueError(f"GSTIN {new_gstin} already exists for {other.company_name}")

            updated = CompanyRecord(
                company_id=current.company_id,
                company_name=new_name,
                normalized_name=normalize_company_name(new_name),
                location=new_loc,
                state=new_state,
                address=new_addr,
                pincode=new_pin,
                gstin=new_gstin,
                pan_no=new_pan,
                msme_no=updates.get("msme_no", current.msme_no).strip().upper(),
                contact_person=updates.get("contact_person", current.contact_person).strip(),
                contact_post=updates.get("contact_post", current.contact_post).strip(),
                contact_number=updates.get("contact_number", current.contact_number).strip(),
                email=updates.get("email", current.email).strip().lower(),
                website=updates.get("website", current.website).strip(),
                source_url=updates.get("source_url", current.source_url).strip(),
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            rows[target_idx] = updated
            self._write_rows_unlocked(rows)
            return updated

    def delete_record(self, company_id: str) -> bool:
        """Delete a company row from Master CSV by company_id."""
        self._ensure_file()
        with FileLock(self.lock_path):
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = [CompanyRecord(**r) for r in csv.DictReader(f) if r.get("company_name")]

            filtered = [r for r in rows if r.company_id != company_id]
            if len(filtered) == len(rows):
                return False

            self._write_rows_unlocked(filtered)
            return True

    def append_if_new(
        self,
        company_name: str,
        location: str,
        state: str = "",
        address: str = "",
        pincode: str = "",
        gstin: str = "",
        pan_no: str = "",
        msme_no: str = "",
        contact_person: str = "",
        contact_post: str = "",
        contact_number: str = "",
        email: str = "",
        website: str = "",
        source_url: str = "",
    ) -> tuple[CompanyRecord, bool]:
        """
        Append a company record to Master CSV only if it does not already exist.
        Returns (record, was_inserted).
        """
        self._ensure_file()
        with FileLock(self.lock_path):
            existing = self._find_duplicate_unlocked(
                company_name=company_name,
                location=location,
                address=address,
                pincode=pincode,
                gstin=gstin,
            )
            if existing is not None:
                return existing, False

            clean_gst = gstin.strip().upper()
            clean_pan = pan_no.strip().upper() or (clean_gst[2:12] if len(clean_gst) == 15 else "")

            record = CompanyRecord(
                company_id=str(uuid.uuid4())[:8],
                company_name=company_name.strip(),
                normalized_name=normalize_company_name(company_name),
                location=location.strip(),
                state=state.strip(),
                address=address.strip(),
                pincode=pincode.strip(),
                gstin=clean_gst,
                pan_no=clean_pan,
                msme_no=msme_no.strip().upper(),
                contact_person=contact_person.strip(),
                contact_post=contact_post.strip(),
                contact_number=contact_number.strip(),
                email=email.strip().lower(),
                website=website.strip(),
                source_url=source_url.strip(),
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
                writer.writerow(record.model_dump())
            return record, True

    def _find_duplicate_unlocked(
        self,
        company_name: str,
        location: str,
        address: str = "",
        pincode: str = "",
        gstin: str = "",
    ) -> Optional[CompanyRecord]:
        """Duplicate check allowing multiple distinct outlets/branches while blocking exact duplicates."""
        norm_name = normalize_company_name(company_name)
        norm_loc = normalize_location(location)
        clean_addr = re.sub(r"[^a-z0-9\s]", " ", address.lower()).strip()
        clean_gstin = gstin.strip().upper()
        clean_pin = pincode.strip()

        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            rows = [CompanyRecord(**r) for r in csv.DictReader(f) if r.get("company_name")]

        for rec in rows:
            rec_addr = re.sub(r"[^a-z0-9\s]", " ", rec.address.lower()).strip()
            rec_pin = rec.pincode.strip()
            addr_conflict = (
                bool(clean_addr and rec_addr)
                and fuzz.token_set_ratio(clean_addr, rec_addr) < 65
            )
            pin_conflict = bool(clean_pin and rec_pin and clean_pin != rec_pin)

            # Distinct outlet at a different address/pincode is NOT a duplicate even if sharing a state GSTIN
            if addr_conflict or pin_conflict:
                continue

            if clean_gstin and rec.gstin.strip().upper() == clean_gstin:
                return rec

            rec_name = rec.normalized_name or normalize_company_name(rec.company_name)
            rec_loc = normalize_location(rec.location)
            same_name = rec_name == norm_name or fuzz.token_sort_ratio(norm_name, rec_name) >= 94
            same_pin = bool(clean_pin and rec_pin == clean_pin)
            same_loc = bool(norm_loc and (norm_loc in rec_loc or rec_loc in norm_loc))
            if same_name and (same_pin or same_loc):
                return rec
        return None

    def _write_rows_unlocked(self, rows: list[CompanyRecord]) -> None:
        """Rewrite Master CSV atomically while FileLock is held."""
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()
            for row in rows:
                writer.writerow(row.model_dump())

    def update_record(self, company_id: str, updates: dict[str, str]) -> Optional[CompanyRecord]:
        """
        Update an existing company row by company_id and save back to Master CSV.
        Raises ValueError if the updated GSTIN conflicts with another stored row.
        """
        self._ensure_file()
        with FileLock(self.lock_path):
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = [CompanyRecord(**r) for r in csv.DictReader(f) if r.get("company_name")]

            target_idx = next((i for i, r in enumerate(rows) if r.company_id == company_id), None)
            if target_idx is None:
                return None

            current = rows[target_idx]
            new_name = updates.get("company_name", current.company_name).strip() or current.company_name
            new_loc = updates.get("location", current.location).strip() or current.location
            new_state = updates.get("state", current.state).strip()
            new_addr = updates.get("address", current.address).strip()
            new_pin = updates.get("pincode", current.pincode).strip()
            new_gstin = updates.get("gstin", current.gstin).strip().upper()
            new_pan = updates.get("pan_no", current.pan_no).strip().upper()
            if not new_pan and len(new_gstin) == 15:
                new_pan = new_gstin[2:12]

            if new_gstin:
                clean_new_addr = re.sub(r"[^a-z0-9\s]", " ", new_addr.lower()).strip()
                for i, other in enumerate(rows):
                    if i != target_idx and other.gstin.strip().upper() == new_gstin:
                        other_addr = re.sub(r"[^a-z0-9\s]", " ", other.address.lower()).strip()
                        addr_diff = bool(clean_new_addr and other_addr) and fuzz.token_set_ratio(clean_new_addr, other_addr) < 65
                        pin_diff = bool(new_pin and other.pincode.strip() and new_pin != other.pincode.strip())
                        if not addr_diff and not pin_diff:
                            raise ValueError(f"GSTIN {new_gstin} already exists for {other.company_name}")

            updated = CompanyRecord(
                company_id=current.company_id,
                company_name=new_name,
                normalized_name=normalize_company_name(new_name),
                location=new_loc,
                state=new_state,
                address=new_addr,
                pincode=new_pin,
                gstin=new_gstin,
                pan_no=new_pan,
                msme_no=updates.get("msme_no", current.msme_no).strip().upper(),
                contact_person=updates.get("contact_person", current.contact_person).strip(),
                contact_post=updates.get("contact_post", current.contact_post).strip(),
                contact_number=updates.get("contact_number", current.contact_number).strip(),
                email=updates.get("email", current.email).strip().lower(),
                website=updates.get("website", current.website).strip(),
                source_url=updates.get("source_url", current.source_url).strip(),
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            rows[target_idx] = updated
            self._write_rows_unlocked(rows)
            return updated

    def delete_record(self, company_id: str) -> bool:
        """Delete a company row from Master CSV by company_id."""
        self._ensure_file()
        with FileLock(self.lock_path):
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = [CompanyRecord(**r) for r in csv.DictReader(f) if r.get("company_name")]

            filtered = [r for r in rows if r.company_id != company_id]
            if len(filtered) == len(rows):
                return False

            self._write_rows_unlocked(filtered)
            return True
