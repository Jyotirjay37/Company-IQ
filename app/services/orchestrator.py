"""Chat orchestrator handling CSV cache check, live search, follow-ups, general Q&A, and persistence."""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass, field
from typing import Literal, Optional

from rapidfuzz import fuzz

from app.models import BatchItemResult, ChatResponse, CompanyCandidate, CompanyRecord
from app.services.csv_store import MasterCSVStore
from app.services.llm_client import (
    call_llm_text,
    extract_companies_batch,
    parse_selection_reply,
)
from app.services.web_lookup import WebLookupService, run_web_search
from app.utils.validators import extract_gstins, normalize_company_name

GREETING_WORDS = {"hi", "hello", "hey", "hii", "hlo", "good morning", "good afternoon", "good evening", "thanks", "thank you"}

GENERAL_QUESTION_PREFIXES = (
    "what is ",
    "what's ",
    "what are ",
    "who is ",
    "who are ",
    "how does ",
    "how do ",
    "how can ",
    "how to ",
    "why ",
    "when ",
    "explain ",
    "define ",
    "can you ",
    "help",
)

FIELD_KEYWORDS = {
    "address": ("address", "office address", "located", "where is", "street"),
    "state": ("state",),
    "gstin": ("gstin", "gst", "gst number", "gst no"),
    "pan_no": ("pan", "pan no", "pan number"),
    "msme_no": ("msme", "udyam", "uam"),
    "pincode": ("pincode", "pin code", "pin", "postal", "zip"),
    "contact": ("contact", "phone", "mobile", "number", "call", "contact person", "director", "post", "designation"),
    "email": ("email", "mail", "e-mail"),
    "website": ("website", "web", "url", "site"),
}


@dataclass
class PendingDisambiguation:
    """Tracks candidate choices when multiple companies match the same name & location."""

    candidates: list[CompanyCandidate] = field(default_factory=list)
    search_provider: str = ""
    from_cache: bool = False
    label: str = ""


@dataclass
class PendingSave:
    """Holds a web-fetched candidate awaiting user Save/Cancel confirmation before CSV write."""

    candidate: CompanyCandidate
    search_provider: str = ""


SAVE_CONFIRM_WORDS = {"save", "yes", "y", "save all", "save to csv", "ok save", "confirm"}
SAVE_CANCEL_WORDS = {"cancel", "no", "n", "cancel all", "discard", "dont save", "don't save"}


class ChatOrchestrator:
    """Main AI assistant coordinator supporting single/batch lookups, Save/Cancel confirmation, CSV Q&A, and general questions."""

    def __init__(self, csv_store: MasterCSVStore, web_lookup: WebLookupService) -> None:
        self.csv_store = csv_store
        self.web_lookup = web_lookup
        self.pending_sessions: dict[str, PendingDisambiguation] = {}
        self.pending_queues: dict[str, list[PendingDisambiguation]] = {}
        self.pending_saves: dict[str, PendingSave] = {}
        self.pending_save_ids_by_session: dict[str, list[str]] = {}
        self.last_company_by_session: dict[str, CompanyRecord] = {}

    async def handle_message(self, session_id: str, message: str) -> ChatResponse:
        """Process a user prompt (single, multi-company batch, save/cancel, follow-up, or general question)."""
        text = message.strip()
        if not text:
            return ChatResponse(
                reply="Ask me anything—enter one or many companies (with or without cities), upload a file, or ask a general question!",
                status="need_info",
            )

        text_lower = text.lower().strip(" ?!.")

        # 0. Save / Cancel text confirmation for pending web-fetched results
        pending_save_ids = self.pending_save_ids_by_session.get(session_id) or []
        if pending_save_ids:
            if text_lower in SAVE_CONFIRM_WORDS:
                return self.confirm_save(session_id, list(pending_save_ids), "save")
            if text_lower in SAVE_CANCEL_WORDS and session_id not in self.pending_sessions:
                return self.confirm_save(session_id, list(pending_save_ids), "cancel")

        # 1. Disambiguation selection reply
        pending = self.pending_sessions.get(session_id)
        if pending and pending.candidates:
            selected = self._resolve_selection(text, pending.candidates)
            if selected is not None:
                self.pending_sessions.pop(session_id, None)
                resp = await self._finalize_candidate(
                    session_id,
                    selected,
                    search_provider=pending.search_provider,
                    from_cache=pending.from_cache,
                )
                if resp.company:
                    self.last_company_by_session[session_id] = resp.company
                # If more disambiguations are queued from a batch, present the next one automatically
                queue = self.pending_queues.get(session_id) or []
                if queue:
                    nxt = queue.pop(0)
                    if not queue:
                        self.pending_queues.pop(session_id, None)
                    self.pending_sessions[session_id] = nxt
                    return ChatResponse(
                        reply=(
                            f"{resp.reply}\n\n---\n"
                            f"Next selection needed for **{nxt.label}** ({len(nxt.candidates)} options):"
                        ),
                        status="disambiguate",
                        company=resp.company,
                        candidates=nxt.candidates,
                        save_id=resp.save_id,
                        csv_saved=resp.csv_saved,
                        search_provider=resp.search_provider,
                    )
                return resp
            if any(kw in text_lower for kw in ("cancel", "reset", "clear", "skip")):
                self.pending_sessions.pop(session_id, None)
                self.pending_queues.pop(session_id, None)
                return ChatResponse(
                    reply="Selection cancelled. You can search another company, upload a file, or ask a general question.",
                    status="general",
                )

        # 2. Greetings & Help
        if text_lower in GREETING_WORDS or text_lower in {"help", "what can you do", "what can you do?"}:
            total = len(self.csv_store.list_all())
            return ChatResponse(
                reply=(
                    f"Hello! I currently have **{total} companies** stored in your Master CSV.\n\n"
                    "You can ask me in any natural format:\n"
                    "- **Single or multiple companies:** `TCS Pune, TCS Ahmedabad` or `Infosys, Wipro, Yash Technologies Indore`\n"
                    "- **Upload a file:** Click the upload button to process an **Image, Excel (.xlsx), or CSV** list of companies\n"
                    "- **Stored CSV / General Q&A:** `What is the address of Yash Technologies?` or `What is GSTIN?`"
                ),
                status="general",
            )

        # 3. Master CSV inventory / filter questions
        csv_inv_resp = self._handle_csv_inventory_query(text_lower)
        if csv_inv_resp is not None:
            return csv_inv_resp

        # 4. Follow-up question about the last company viewed in this session
        last_rec = self.last_company_by_session.get(session_id)
        if last_rec and self._is_followup_question(text_lower):
            return await self._answer_company_field_query(last_rec, text_lower, session_id)

        # 5. Extract 1 or many (company_name, location) pairs from flexible prompt
        pairs = await extract_companies_batch(text)

        # 5a. Conceptual / general question check
        if not pairs or (
            len(pairs) == 1
            and not pairs[0][1]
            and self._is_conceptual_question(text_lower)
        ):
            return await self._answer_general_question(text)

        # 5b. Multi-company prompt (2 to 100+ companies in one prompt)
        if len(pairs) > 1:
            return await self.handle_batch(session_id, pairs)

        company_name, location = pairs[0]

        # Check if user asked about a company/GSTIN already stored in CSV (even without repeating city)
        if company_name:
            csv_matches, target_gstin = self._find_csv_matches(company_name, location)
            requested_field = self._detect_requested_field(text_lower)
            if len(csv_matches) == 1:
                rec = csv_matches[0]
                norm_q = normalize_company_name(company_name)
                norm_r = rec.normalized_name or normalize_company_name(rec.company_name)
                gst_matched = bool(target_gstin and rec.gstin.strip().upper() == target_gstin)
                if gst_matched or fuzz.token_sort_ratio(norm_q, norm_r) >= 82 or (
                    not location and requested_field is not None
                ):
                    self.last_company_by_session[session_id] = rec
                    if requested_field:
                        return await self._answer_company_field_query(rec, text_lower, session_id)
                    return ChatResponse(
                        reply=self._format_record_reply(rec, from_cache=True, saved=False),
                        status="found_cache",
                        company=rec,
                        csv_saved=False,
                        search_provider="master_csv",
                    )
            if len(csv_matches) > 1:
                candidates = [
                    CompanyCandidate(
                        company_name=m.company_name,
                        location=m.location,
                        state=m.state,
                        address=m.address,
                        pincode=m.pincode,
                        gstin=m.gstin,
                        pan_no=m.pan_no,
                        msme_no=m.msme_no,
                        contact_person=m.contact_person,
                        contact_post=m.contact_post,
                        contact_number=m.contact_number,
                        email=m.email,
                        website=m.website,
                        source_url=m.source_url,
                    )
                    for m in csv_matches[:12]
                ]
                self.pending_sessions[session_id] = PendingDisambiguation(
                    candidates=candidates, search_provider="master_csv", from_cache=True
                )
                return ChatResponse(
                    reply=self._format_disambiguation_prompt(company_name, location or "Master CSV", candidates),
                    status="disambiguate",
                    candidates=candidates,
                    search_provider="master_csv",
                )

        # 6. Single-company Cache Miss (with or without location) -> Fetch real-time data from the web
        candidates, provider = await self.web_lookup.search_company(company_name, location)
        if not candidates:
            loc_phrase = f" in **{location}**" if location else ""
            hint = (
                " Free anonymous search may be temporarily rate-limited by search engines — "
                "click **API Keys** above to add a **Gemini**, **Tavily**, or **Serper** key for reliable live Google Search results."
                if provider == "duckduckgo"
                else " Try providing the full registered company name or including a city/area."
            )
            return ChatResponse(
                reply=(
                    f"I searched the web in real time for **{company_name}**{loc_phrase}, "
                    f"but couldn't find verifiable GSTIN or contact details.{hint}"
                ),
                status="not_found",
                search_provider=provider,
            )

        # 7. Multiple matches across cities or outlets -> Ask user which city/outlet they want
        if len(candidates) > 1:
            self.pending_sessions[session_id] = PendingDisambiguation(
                candidates=candidates,
                search_provider=provider,
                from_cache=False,
                label=f"{company_name}{f' ({location})' if location else ''}",
            )
            return ChatResponse(
                reply=self._format_disambiguation_prompt(
                    company_name, location or "multiple cities/locations", candidates
                ),
                status="disambiguate",
                candidates=candidates,
                search_provider=provider,
            )

        # 8. Single match -> Enrich, check CSV dedup, and ask Save/Cancel if new
        resp = await self._finalize_candidate(
            session_id, candidates[0], search_provider=provider, from_cache=False
        )
        if resp.company:
            self.last_company_by_session[session_id] = resp.company
        return resp

    async def handle_batch(
        self,
        session_id: str,
        pairs: list[tuple[str, str]],
        source_label: str = "",
    ) -> ChatResponse:
        """
        Look up a batch of companies (from multi-company prompt or uploaded file).
        Checks Master CSV first for every entry, fetches live web data for misses,
        and holds new entries as pending Save/Cancel confirmation before CSV write.
        """
        sem = asyncio.Semaphore(4)
        pending_queue: list[PendingDisambiguation] = []
        last_provider = "master_csv"

        async def process_one(comp: str, loc: str) -> BatchItemResult:
            nonlocal last_provider
            async with sem:
                csv_matches, target_gstin = self._find_csv_matches(comp, loc)
                if len(csv_matches) == 1:
                    rec = csv_matches[0]
                    norm_q = normalize_company_name(comp)
                    norm_r = rec.normalized_name or normalize_company_name(rec.company_name)
                    gst_matched = bool(target_gstin and rec.gstin.strip().upper() == target_gstin)
                    if gst_matched or not loc or fuzz.token_sort_ratio(norm_q, norm_r) >= 82:
                        return BatchItemResult(
                            query_company=comp,
                            query_location=loc,
                            status="found_cache",
                            company=rec,
                            csv_saved=False,
                            note="Already in Master CSV",
                        )
                elif len(csv_matches) > 1:
                    cands = [
                        CompanyCandidate(
                            company_name=m.company_name,
                            location=m.location,
                            state=m.state,
                            address=m.address,
                            pincode=m.pincode,
                            gstin=m.gstin,
                            pan_no=m.pan_no,
                            msme_no=m.msme_no,
                            contact_person=m.contact_person,
                            contact_post=m.contact_post,
                            contact_number=m.contact_number,
                            email=m.email,
                            website=m.website,
                            source_url=m.source_url,
                        )
                        for m in csv_matches[:12]
                    ]
                    return BatchItemResult(
                        query_company=comp,
                        query_location=loc,
                        status="disambiguate",
                        candidates=cands,
                        note=f"{len(cands)} CSV matches — choose one",
                    )

                candidates, provider = await self.web_lookup.search_company(comp, loc)
                last_provider = provider
                if not candidates:
                    return BatchItemResult(
                        query_company=comp,
                        query_location=loc,
                        status="not_found",
                        note="No verifiable match found",
                    )
                if len(candidates) > 1:
                    return BatchItemResult(
                        query_company=comp,
                        query_location=loc,
                        status="disambiguate",
                        candidates=candidates,
                        note=f"{len(candidates)} matches found — choose one",
                    )

                finalized = await self._finalize_candidate(
                    session_id, candidates[0], search_provider=provider, from_cache=False
                )
                return BatchItemResult(
                    query_company=comp,
                    query_location=loc,
                    status=finalized.status if finalized.status in {"found_cache", "confirm_save"} else "found_web",
                    company=finalized.company,
                    save_id=finalized.save_id,
                    csv_saved=False,
                    note="Already in Master CSV" if finalized.status == "found_cache" else "Ready to Save",
                )

        results = await asyncio.gather(*(process_one(c, l) for c, l in pairs))

        pending_save_cnt = sum(1 for r in results if r.status == "confirm_save")
        cached_cnt = sum(1 for r in results if r.status == "found_cache")
        disamb_items = [r for r in results if r.status == "disambiguate" and r.candidates]
        not_found_cnt = sum(1 for r in results if r.status == "not_found")

        for r in disamb_items:
            lbl = f"{r.query_company}{f' ({r.query_location})' if r.query_location else ''}"
            pending_queue.append(
                PendingDisambiguation(
                    candidates=r.candidates,
                    search_provider=last_provider,
                    from_cache=False,
                    label=lbl,
                )
            )

        first_candidates: list[CompanyCandidate] = []
        disamb_note = ""
        if pending_queue:
            first = pending_queue.pop(0)
            self.pending_sessions[session_id] = first
            if pending_queue:
                self.pending_queues[session_id] = pending_queue
            else:
                self.pending_queues.pop(session_id, None)
            first_candidates = first.candidates
            disamb_note = f"\n\nSelect the match for **{first.label}** below (or type `skip`):"

        save_note = (
            " Click **Save** on rows (or **Save All**) to store them in Master CSV, or **Cancel** to skip."
            if pending_save_cnt > 0
            else ""
        )
        origin = f" from **{source_label}**" if source_label else ""
        summary = (
            f"Processed **{len(results)} companies**{origin}: "
            f"**{pending_save_cnt}** ready to save, **{cached_cnt}** already in CSV, "
            f"**{len(disamb_items)}** need selection, **{not_found_cnt}** not found."
            f"{save_note}{disamb_note}"
        )

        return ChatResponse(
            reply=summary,
            status="batch",
            candidates=first_candidates,
            batch_results=list(results),
            csv_saved=False,
            search_provider=last_provider,
        )

    async def _answer_company_field_query(
        self, rec: CompanyRecord, text_lower: str, session_id: str
    ) -> ChatResponse:
        """Answer a specific question (e.g., address/gstin/phone) for a company stored in CSV."""
        field_asked = self._detect_requested_field(text_lower)

        # If the user asks for a missing field (address/email/website/pan/msme/contact), enrich from live web and update CSV!
        needs_enrichment = (
            (field_asked == "address" and not rec.address)
            or (field_asked == "email" and not rec.email)
            or (field_asked == "website" and not rec.website)
            or (field_asked == "msme_no" and not rec.msme_no)
            or (field_asked == "contact" and (not rec.contact_person or not rec.contact_post or not rec.contact_number))
        )
        if needs_enrichment:
            cand = CompanyCandidate(
                company_name=rec.company_name,
                location=rec.location,
                state=rec.state,
                address=rec.address,
                pincode=rec.pincode,
                gstin=rec.gstin,
                pan_no=rec.pan_no,
                msme_no=rec.msme_no,
                contact_person=rec.contact_person,
                contact_post=rec.contact_post,
                contact_number=rec.contact_number,
                email=rec.email,
                website=rec.website,
                source_url=rec.source_url,
            )
            enriched = await self.web_lookup.enrich_candidate(cand)
            changed = (
                enriched.address != rec.address
                or enriched.state != rec.state
                or enriched.pan_no != rec.pan_no
                or enriched.msme_no != rec.msme_no
                or enriched.contact_person != rec.contact_person
                or enriched.contact_post != rec.contact_post
                or enriched.contact_number != rec.contact_number
                or enriched.email != rec.email
                or enriched.website != rec.website
            )
            if changed:
                updated = self.csv_store.update_record(
                    rec.company_id,
                    {
                        "state": enriched.state or rec.state,
                        "address": enriched.address or rec.address,
                        "pincode": enriched.pincode or rec.pincode,
                        "pan_no": enriched.pan_no or rec.pan_no,
                        "msme_no": enriched.msme_no or rec.msme_no,
                        "contact_person": enriched.contact_person or rec.contact_person,
                        "contact_post": enriched.contact_post or rec.contact_post,
                        "contact_number": enriched.contact_number or rec.contact_number,
                        "email": enriched.email or rec.email,
                        "website": enriched.website or rec.website,
                    },
                )
                if updated:
                    rec = updated
                    self.last_company_by_session[session_id] = rec
                    return ChatResponse(
                        reply=self._format_record_reply(rec, from_cache=False, saved=True),
                        status="found_web",
                        company=rec,
                        csv_saved=True,
                        search_provider="enrichment",
                    )

        return ChatResponse(
            reply=self._format_record_reply(rec, from_cache=True, saved=False),
            status="found_cache",
            company=rec,
            csv_saved=False,
            search_provider="master_csv",
        )

    def _handle_csv_inventory_query(self, text_lower: str) -> Optional[ChatResponse]:
        """Answer questions about the contents of Master CSV itself."""
        is_inventory = any(
            phrase in text_lower
            for phrase in (
                "how many companies",
                "count of companies",
                "total companies",
                "list all companies",
                "show all companies",
                "show csv",
                "list companies",
                "companies in csv",
                "stored in csv",
                "saved in csv",
                "missing address",
                "without address",
            )
        )
        if not is_inventory:
            return None

        records = self.csv_store.list_all()
        if "missing address" in text_lower or "without address" in text_lower:
            missing = [r for r in records if not r.address.strip()]
            if not missing:
                return ChatResponse(
                    reply=f"All **{len(records)}** companies in Master CSV already have an address filled in.",
                    status="general",
                )
            lines = [f"**{len(missing)}** companies in Master CSV currently have no address:"]
            lines.extend(f"- **{r.company_name}** ({r.location})" for r in missing[:15])
            lines.append("\nYou can click **Edit** in the **Master CSV Store** sidebar to add an address directly.")
            return ChatResponse(reply="\n".join(lines), status="general")

        # Check if user filtered by a specific city ("list companies in indore")
        city_match = re.search(r"\b(?:in|from|at)\s+([a-z\s]{3,30})$", text_lower)
        non_cities = {"csv", "master csv", "database", "db", "store", "file", "table", "memory"}
        if city_match and city_match.group(1).strip() not in non_cities:
            city = city_match.group(1).strip()
            filtered = [r for r in records if city in r.location.lower()]
            if not filtered:
                return ChatResponse(
                    reply=f"No companies for **{city.title()}** are stored in Master CSV yet.",
                    status="general",
                )
            lines = [f"Found **{len(filtered)}** stored companies in **{city.title()}**:"]
            lines.extend(
                f"- **{r.company_name}** — GSTIN: `{r.gstin or 'N/A'}` | PIN: {r.pincode or 'N/A'}"
                for r in filtered[:20]
            )
            return ChatResponse(reply="\n".join(lines), status="general")

        if not records:
            return ChatResponse(
                reply="Your Master CSV is currently empty. Ask me about any company and location to add the first record!",
                status="general",
            )
        lines = [f"You currently have **{len(records)} companies** stored in Master CSV:"]
        lines.extend(
            f"- **{r.company_name}** ({r.location}) — GSTIN: `{r.gstin or 'N/A'}`"
            for r in records[:20]
        )
        if len(records) > 20:
            lines.append(f"...and {len(records) - 20} more in the **Master CSV Store** sidebar.")
        return ChatResponse(reply="\n".join(lines), status="general")

    async def _answer_general_question(self, question: str) -> ChatResponse:
        """Answer general questions using configured LLM or built-in GST/web-grounded fallback."""
        q_lower = question.lower().strip()

        # Fast built-in explanation for GSTIN questions if no LLM key is set
        llm_answer = await call_llm_text(question)
        if llm_answer:
            return ChatResponse(reply=llm_answer, status="general", search_provider="llm")

        if "gstin" in q_lower or "gst number" in q_lower or "state code" in q_lower:
            return ChatResponse(
                reply=(
                    "A **GSTIN** (Goods and Services Tax Identification Number) is a **15-character** tax ID in India:\n"
                    "- **Chars 1–2:** State code (e.g., `27` = Maharashtra, `23` = Madhya Pradesh, `29` = Karnataka, `07` = Delhi)\n"
                    "- **Chars 3–12:** 10-character PAN of the business\n"
                    "- **Char 13:** Registration number of the entity within that state\n"
                    "- **Char 14:** `Z` by default\n"
                    "- **Char 15:** Checksum digit for validation."
                ),
                status="general",
                search_provider="built-in",
            )

        # Try live web snippets for general factual questions
        results = await run_web_search(question, max_results=3)
        snippets = [r.get("snippet", "").strip() for r in results if r.get("snippet")]
        if snippets:
            summary = "\n\n".join(f"- {s}" for s in snippets[:3])
            return ChatResponse(
                reply=f"Here is what I found from the web:\n\n{summary}",
                status="general",
                search_provider="web_search",
            )

        return ChatResponse(
            reply=(
                "I can answer general questions directly when a **Gemini** or **OpenAI** key is added in **API Keys**, "
                "or look up any Indian company's GSTIN, address, pincode, and contact details when you share its name and city."
            ),
            status="general",
        )

    @staticmethod
    def _detect_requested_field(text_lower: str) -> Optional[str]:
        for field_name, keywords in FIELD_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                return field_name
        return None

    @staticmethod
    def _is_followup_question(text_lower: str) -> bool:
        has_pronoun = bool(re.search(r"\b(its|it|their|this company|that company)\b", text_lower))
        if has_pronoun:
            return True
        if text_lower.startswith(("what is a ", "what is ", "explain ", "define ", "how does ", "how do ")):
            # Only treat "what is the <field>" as a follow-up on the active company; "what is GSTIN?" is general
            if not re.search(r"\bthe\s+(?:address|gstin|gst|pincode|pin|contact|phone|mobile)\b", text_lower):
                return False
        short_field_ask = len(text_lower.split()) <= 5 and any(
            kw in text_lower for kws in FIELD_KEYWORDS.values() for kw in kws
        )
        return short_field_ask

    @staticmethod
    def _looks_like_general_question(text_lower: str) -> bool:
        return text_lower.startswith(GENERAL_QUESTION_PREFIXES) or text_lower.endswith("?")

    @staticmethod
    def _is_conceptual_question(text_lower: str) -> bool:
        """
        Return True for general knowledge/GST concept queries (e.g. 'What is GSTIN?', 'Who is CEO of X?'),
        while returning False for direct company lookup asks (e.g. 'Find GSTIN for Infosys', 'Address of Nestle India').
        """
        if text_lower.startswith(("who is ", "who are ", "how does ", "how do ", "how can ", "how to ", "why ", "when ", "explain ", "define ")):
            return True
        if text_lower.startswith(("what is ", "what's ", "what are ")):
            # Treat "What is the address/gstin/contact of <Company>?" as a company lookup, otherwise general Q&A
            asks_company_field = bool(
                re.search(
                    r"\b(?:address|gstin|gst\s*no|gst\s*number|pincode|pin\s*code|contact|phone|mobile)\s+(?:of|for)\s+\w+",
                    text_lower,
                )
            )
            return not asks_company_field
        return False

    def _find_csv_matches(self, query_name: str, location: str) -> tuple[list[CompanyRecord], str]:
        """Search Master CSV by exact 15-char GSTIN first when present, else by company name + location."""
        gst_hits = extract_gstins(query_name.upper())
        if gst_hits:
            target_gstin = gst_hits[0]
            by_gst = self.csv_store.find_by_gstin(target_gstin)
            if by_gst:
                return by_gst, target_gstin
            return [], target_gstin
        return self.csv_store.find_matches(query_name, location), ""

    async def _finalize_candidate(
        self,
        session_id: str,
        candidate: CompanyCandidate,
        search_provider: str,
        from_cache: bool,
    ) -> ChatResponse:
        if not from_cache:
            candidate = await self.web_lookup.enrich_candidate(candidate)

        existing = self.csv_store.find_duplicate(
            company_name=candidate.company_name,
            location=candidate.location,
            address=candidate.address,
            pincode=candidate.pincode,
            gstin=candidate.gstin,
        )
        if existing is not None:
            return ChatResponse(
                reply=self._format_record_reply(existing, from_cache=True, saved=False),
                status="found_cache",
                company=existing,
                csv_saved=False,
                search_provider=search_provider,
            )

        save_id = str(uuid.uuid4())[:8]
        self.pending_saves[save_id] = PendingSave(
            candidate=candidate, search_provider=search_provider
        )
        sess_list = self.pending_save_ids_by_session.setdefault(session_id, [])
        sess_list.append(save_id)

        clean_gst = candidate.gstin.strip().upper()
        clean_pan = candidate.pan_no.strip().upper() or (clean_gst[2:12] if len(clean_gst) == 15 else "")
        preview = CompanyRecord(
            company_id=f"pending:{save_id}",
            company_name=candidate.company_name.strip(),
            normalized_name=normalize_company_name(candidate.company_name),
            location=candidate.location.strip(),
            state=candidate.state.strip(),
            address=candidate.address.strip(),
            pincode=candidate.pincode.strip(),
            gstin=clean_gst,
            pan_no=clean_pan,
            msme_no=candidate.msme_no.strip().upper(),
            contact_person=candidate.contact_person.strip(),
            contact_post=candidate.contact_post.strip(),
            contact_number=candidate.contact_number.strip(),
            email=candidate.email.strip().lower(),
            website=candidate.website.strip(),
            source_url=candidate.source_url.strip(),
        )
        return ChatResponse(
            reply=(
                "Fetched **live from the web**. Review the details below and click **Save** "
                "to add this company to Master CSV, or **Cancel** to skip saving."
            ),
            status="confirm_save",
            company=preview,
            save_id=save_id,
            csv_saved=False,
            search_provider=search_provider,
        )

    def confirm_save(
        self,
        session_id: str,
        save_ids: list[str],
        action: Literal["save", "cancel"],
    ) -> ChatResponse:
        """Persist or discard pending web-fetched company records after user confirmation."""
        target_ids = save_ids or list(self.pending_save_ids_by_session.get(session_id) or [])
        if not target_ids:
            return ChatResponse(
                reply="There are no pending company details waiting to be saved.",
                status="general",
            )

        sess_list = self.pending_save_ids_by_session.get(session_id) or []

        if action == "cancel":
            cancelled = 0
            for sid in target_ids:
                if self.pending_saves.pop(sid, None) is not None:
                    cancelled += 1
                if sid in sess_list:
                    sess_list.remove(sid)
            if not sess_list:
                self.pending_save_ids_by_session.pop(session_id, None)
            return ChatResponse(
                reply=f"Cancelled — {cancelled or 1} pending record(s) not saved to Master CSV.",
                status="general",
                csv_saved=False,
            )

        saved_records: list[CompanyRecord] = []
        inserted_any = False
        last_provider = "web"
        for sid in target_ids:
            pending = self.pending_saves.pop(sid, None)
            if sid in sess_list:
                sess_list.remove(sid)
            if pending is None:
                continue
            cand = pending.candidate
            last_provider = pending.search_provider or "web"
            record, inserted = self.csv_store.append_if_new(
                company_name=cand.company_name,
                location=cand.location,
                state=cand.state,
                address=cand.address,
                pincode=cand.pincode,
                gstin=cand.gstin,
                pan_no=cand.pan_no,
                msme_no=cand.msme_no,
                contact_person=cand.contact_person,
                contact_post=cand.contact_post,
                contact_number=cand.contact_number,
                email=cand.email,
                website=cand.website,
                source_url=cand.source_url,
            )
            saved_records.append(record)
            if inserted:
                inserted_any = True

        if not sess_list:
            self.pending_save_ids_by_session.pop(session_id, None)

        if not saved_records:
            return ChatResponse(
                reply="That result was already handled or expired.",
                status="general",
                csv_saved=False,
            )

        if len(saved_records) == 1:
            rec = saved_records[0]
            self.last_company_by_session[session_id] = rec
            return ChatResponse(
                reply=self._format_record_reply(rec, from_cache=(not inserted_any), saved=inserted_any),
                status="found_web" if inserted_any else "found_cache",
                company=rec,
                csv_saved=inserted_any,
                search_provider=last_provider,
            )

        names = ", ".join(f"**{r.company_name}**" for r in saved_records[:10])
        more = f" (+{len(saved_records) - 10} more)" if len(saved_records) > 10 else ""
        return ChatResponse(
            reply=f"Saved **{len(saved_records)}** companies to Master CSV: {names}{more}.",
            status="found_web",
            company=saved_records[-1],
            csv_saved=inserted_any,
            search_provider=last_provider,
        )

    def _resolve_selection(
        self, message: str, candidates: list[CompanyCandidate]
    ) -> CompanyCandidate | None:
        idx = parse_selection_reply(message, len(candidates))
        if idx is not None:
            return candidates[idx]

        msg_lower = message.lower().strip()
        best_score = 0
        best_cand: CompanyCandidate | None = None
        for cand in candidates:
            if cand.pincode and cand.pincode in msg_lower:
                return cand
            if cand.gstin and cand.gstin.lower() in msg_lower:
                return cand
            score = fuzz.token_set_ratio(
                msg_lower,
                f"{cand.company_name} {cand.location} {cand.address} {cand.snippet}".lower(),
            )
            if score > best_score:
                best_score = score
                best_cand = cand
        return best_cand if best_score >= 65 else None

    @staticmethod
    def _format_disambiguation_prompt(
        company_name: str, location: str, candidates: list[CompanyCandidate]
    ) -> str:
        lines = [
            f"I found **{len(candidates)} matching companies** for **{company_name}** in **{location}**. Which one are you looking for?\n"
        ]
        for idx, c in enumerate(candidates, start=1):
            parts = [f"**{idx}. {c.company_name}**"]
            meta = []
            if c.location:
                meta.append(c.location)
            if c.address:
                meta.append(c.address)
            if c.pincode:
                meta.append(f"PIN: {c.pincode}")
            if c.gstin:
                meta.append(f"GSTIN: `{c.gstin}`")
            if meta:
                parts.append(f"({', '.join(meta)})")
            lines.append(" ".join(parts))
        lines.append("\nReply with the option number (e.g. `1`) or click one of the choices below.")
        return "\n".join(lines)

    @staticmethod
    def _format_record_reply(rec: CompanyRecord, from_cache: bool, saved: bool) -> str:
        source_note = (
            "Retrieved from **Master CSV** (already recorded — no duplicate added)."
            if from_cache
            else "Fetched **live from the web** and saved to **Master CSV**."
        )
        return (
            f"{source_note}\n\n"
            f"- **Company Name:** {rec.company_name}\n"
            f"- **Location (City):** {rec.location}\n"
            f"- **State:** {rec.state or 'Not publicly listed'}\n"
            f"- **Address:** {rec.address or 'Not publicly listed'}\n"
            f"- **Pincode:** {rec.pincode or 'Not publicly listed'}\n"
            f"- **GSTIN:** `{rec.gstin or 'Not publicly listed'}`\n"
            f"- **PAN No.:** `{rec.pan_no or 'Not publicly listed'}`\n"
            f"- **MSME No.:** `{rec.msme_no or 'Not publicly listed'}`\n"
            f"- **Contact Person:** {rec.contact_person or 'Not publicly listed'}\n"
            f"- **Contact Post:** {rec.contact_post or 'Not publicly listed'}\n"
            f"- **Contact Number:** {rec.contact_number or 'Not publicly listed'}\n"
            f"- **Email ID:** {rec.email or 'Not publicly listed'}\n"
            f"- **Website:** {rec.website or 'Not publicly listed'}"
        )
