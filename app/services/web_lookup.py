"""Real-time web search, page fetching, and structured company data extraction."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import threading
import time
from itertools import zip_longest
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from rapidfuzz import fuzz

from app.config import settings
from app.models import CompanyCandidate
from app.services.llm_client import call_llm_json
from app.utils.validators import (
    GENERIC_BRAND_STOPWORDS,
    GST_STATE_CODE_MAP,
    _is_directory_domain,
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
    infer_state_from_location,
    is_company_website,
    normalize_company_name,
)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
}

SKIP_DOMAINS = {"facebook.com", "instagram.com", "linkedin.com", "twitter.com", "x.com", "youtube.com"}


def _extract_labeled_name(text: str, labels_regex: str) -> str:
    """Extract a clean organization/person name following a structured GST label."""
    m = (
        re.search(
            rf"^(?:{labels_regex})[ \t]*:[ \t]*([^\n]{{3,90}})$",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        or re.search(
            rf"^(?:{labels_regex})[ \t]*\n([^\n]{{3,90}})$",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        or re.search(
            rf"(?:{labels_regex})[ \t]*[:\-]?[ \t]*([A-Z][A-Za-z0-9&.,'()\-/ ]{{2,80}}?)(?=[ \t]*(?:GST|PAN|State|Finding|1\)|\n|$))",
            text,
        )
    )
    if not m:
        return ""
    val = re.sub(r"[\u2139\ufe0e\ufe0f]+", "", m.group(1)).strip(" .,-|")
    bad_vals = {
        "na", "n/a", "nil", "none", "not available", "visit department website",
        "gstzen", "gstserver", "statewise", "finding", "invalid", "gstin status",
    }
    if (
        len(val) < 3
        or extract_gstins(val.upper())
        or val.lower() in bad_vals
        or val.lower().startswith(("finding gst", "invalid "))
    ):
        return ""
    return val


def _clean_page_title(title: str, fallback_company: str) -> str:
    """Strip portal/GST prefixes and suffixes from titles to recover clean company name."""
    cleaned = re.sub(
        r"^(?:Find\s+GST\s+Number\s+[A-Z0-9]{15}\s*\|\s*|PAN\s+[A-Z0-9]{10}\s*[-–|:]\s*|GSTIN?\s+[A-Z0-9]{15}\s*[-–|:]\s*|GST\s+(?:Number|Details)\s+(?:for|of)\s+)",
        "",
        title.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.split(
        r"\s*[\|\-–—]\s*|\s*,\s*(?:[A-Za-z\s]*GST\b|India\b)|\s+(?:is\s+)?(?:GSTIN?\s*[A-Z0-9]{15}|[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]|Know\s*Your\s*GST|GST\s*Details|GST\s*number|IndiaMART|Justdial|ZaubaCorp|Tofler|ClearTax|MasterGST|TradeIndia)",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = re.sub(r"\s+is$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-|")
    if extract_gstins(fallback_company.upper()):
        generic_titles = {
            "gst", "gstin", "gst number", "gstzen", "gstserver",
            "find gst numbers", "know your gst", "masters india", "pice", "statewise", "finding",
        }
        if (
            not cleaned
            or len(cleaned) < 3
            or extract_gstins(cleaned.upper())
            or cleaned.lower() in generic_titles
        ):
            return fallback_company
        return cleaned
    if not cleaned or len(cleaned) < 3 or fuzz.token_set_ratio(normalize_company_name(fallback_company), normalize_company_name(cleaned)) < 45:
        return fallback_company
    return cleaned


def _decode_bing_url(url: str) -> str:
    if "bing.com/ck/a" in url:
        val = parse_qs(urlparse(url).query).get("u", [""])[0]
        if val.startswith("a1"):
            try:
                padded = val[2:] + "=" * (-len(val[2:]) % 4)
                return base64.urlsafe_b64decode(padded).decode("utf-8", "ignore")
            except Exception:
                return url
    return url


async def _search_tavily(query: str, max_results: int = 5) -> list[dict[str, str]]:
    payload = {
        "api_key": settings.tavily_api_key,
        "query": query,
        "search_depth": "advanced",
        "max_results": max_results,
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post("https://api.tavily.com/search", json=payload)
        resp.raise_for_status()
        data = resp.json()
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
        }
        for item in data.get("results", [])
    ]


async def _search_serper(query: str, max_results: int = 5) -> list[dict[str, str]]:
    headers = {"X-API-KEY": settings.serper_api_key, "Content-Type": "application/json"}
    payload = {"q": query, "gl": "in", "num": max_results}
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post("https://google.serper.dev/search", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": item.get("snippet", ""),
        }
        for item in data.get("organic", [])
    ]


_DDGS_LOCK = threading.Lock()


def _search_ddgs_sync(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Query ddgs sequentially under a lock to prevent concurrent rate-limits."""
    backends = ("bing", "auto") if query.startswith('"') else ("auto", "bing")
    with _DDGS_LOCK:
        for backend in backends:
            try:
                items = DDGS(timeout=4).text(
                    query, region="in-en", max_results=max_results, backend=backend
                )
                if items:
                    out: list[dict[str, str]] = []
                    for item in items:
                        href = item.get("href", "") or ""
                        if href.startswith("/"):
                            href = f"https://www.mojeek.com{href}"
                        out.append(
                            {
                                "title": item.get("title", "") or "",
                                "url": href,
                                "snippet": item.get("body", "") or "",
                            }
                        )
                    return out
            except Exception:
                time.sleep(0.1)
                continue
    return []


async def _search_bing_html(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Lightweight Bing HTML fallback when ddgs misses a query."""
    try:
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
            resp = await client.get(
                "https://www.bing.com/search",
                params={"q": query, "cc": "IN", "setlang": "en"},
                headers=BROWSER_HEADERS,
            )
            if resp.status_code != 200:
                return []
        soup = BeautifulSoup(resp.text, "html.parser")
        results: list[dict[str, str]] = []
        for li in soup.select("li.b_algo")[:max_results]:
            a = li.select_one("h2 a")
            if not a:
                continue
            snip_el = li.select_one(".b_caption p") or li
            results.append(
                {
                    "title": a.get_text(" ", strip=True),
                    "url": _decode_bing_url(a.get("href", "")),
                    "snippet": snip_el.get_text(" ", strip=True),
                }
            )
        return results
    except Exception:
        return []


_FAILED_SEARCH_KEYS: set[str] = set()


async def run_web_search(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Run live search using configured provider with ddgs + Bing HTML fallback."""
    provider = settings.active_search_provider()
    try:
        if provider == "tavily" and settings.tavily_api_key not in _FAILED_SEARCH_KEYS:
            return await _search_tavily(query, max_results)
        if provider == "serper" and settings.serper_api_key not in _FAILED_SEARCH_KEYS:
            return await _search_serper(query, max_results)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {401, 403}:
            key = settings.serper_api_key if provider == "serper" else settings.tavily_api_key
            if key:
                _FAILED_SEARCH_KEYS.add(key)
    except Exception:
        pass

    ddgs_res = await asyncio.to_thread(_search_ddgs_sync, query, max_results)
    if ddgs_res or query.startswith('"'):
        return ddgs_res
    return await _search_bing_html(query, max_results)


def _extract_structured_lines(soup: BeautifulSoup) -> str:
    """Extract clean 'Key: Value' lines from HTML tables and definition lists."""
    lines: list[str] = []
    for tr in soup.select("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.select("th, td")]
        if len(cells) >= 2 and cells[0] and cells[1] and len(cells[0]) <= 60:
            lines.append(f"{cells[0]}: {cells[1]}")
    for dl in soup.select("dl"):
        for dt, dd in zip(dl.select("dt"), dl.select("dd")):
            k = re.sub(r"\s+", " ", dt.get_text(" ", strip=True))
            v = re.sub(r"\s+", " ", dd.get_text(" ", strip=True))
            if k and v and len(k) <= 60:
                lines.append(f"{k}: {v}")
    return "\n".join(lines)


def _extract_contact_page_links(html: str, base_url: str) -> list[str]:
    """Return up to 2 same-host URLs whose href/text point to a Contact page."""
    soup = BeautifulSoup(html, "html.parser")
    base_host = urlparse(base_url).netloc.lower().lstrip("www.")
    links: list[str] = []
    for a in soup.select("a[href]"):
        href = (a.get("href") or "").strip()
        label = a.get_text(" ", strip=True).lower()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        if "contact" not in href.lower() and "contact" not in label:
            continue
        full = urljoin(base_url, href)
        host = urlparse(full).netloc.lower().lstrip("www.")
        if host == base_host and full.rstrip("/") != base_url.rstrip("/") and full not in links:
            links.append(full)
        if len(links) >= 2:
            break
    return links


def _extract_jsonld_contacts(soup: BeautifulSoup) -> str:
    """Extract organization telephone, email, and address fields from JSON-LD schema scripts."""
    hints: list[str] = []

    def walk(obj: object) -> None:
        if isinstance(obj, list):
            for it in obj:
                walk(it)
            return
        if not isinstance(obj, dict):
            return
        tel = obj.get("telephone")
        if isinstance(tel, str) and tel.strip():
            hints.append(f"Phone: {tel.strip()}")
        elif isinstance(tel, list):
            for t in tel[:3]:
                if isinstance(t, str) and t.strip():
                    hints.append(f"Phone: {t.strip()}")
        em = obj.get("email")
        if isinstance(em, str) and "@" in em:
            hints.append(f"Email: {em.strip()}")
        addr = obj.get("address")
        if isinstance(addr, dict):
            parts = [
                str(addr.get(k, "")).strip()
                for k in ("streetAddress", "addressLocality", "addressRegion", "postalCode")
                if addr.get(k)
            ]
            if parts:
                hints.append(f"Address: {', '.join(parts)}")
        for k in ("@graph", "contactPoint", "mainEntity", "publisher", "author"):
            if k in obj:
                walk(obj[k])

    for script in soup.select("script[type='application/ld+json']"):
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            walk(json.loads(raw))
        except Exception:
            continue
    return "\n".join(dict.fromkeys(hints))


async def fetch_page_text(
    client: httpx.AsyncClient, url: str, contact_links_out: list[str] | None = None
) -> str:
    """Fetch visible page text while preserving JSON-LD schema, header contacts, and bottom footer."""
    if not url.startswith("http"):
        return ""
    domain = urlparse(url).netloc.lower().lstrip("www.")
    if any(skip in domain for skip in SKIP_DOMAINS) or "mojeek.com/go/" in url or url.lower().endswith(".pdf"):
        return ""
    try:
        resp = await client.get(url, headers=BROWSER_HEADERS)
        if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
            return ""
        is_dir = _is_directory_domain(url)
        soup = BeautifulSoup(resp.text, "html.parser")
        extra_contacts: list[str] = []
        jsonld_text = ""
        if not is_dir:
            jsonld_text = _extract_jsonld_contacts(soup)
            if contact_links_out is not None:
                contact_links_out.extend(_extract_contact_page_links(resp.text, str(resp.url)))
            for a in soup.select("a[href^='mailto:'], a[href^='tel:']"):
                href = (a.get("href") or "").strip()
                if href.lower().startswith("mailto:"):
                    extra_contacts.append(href[7:].split("?")[0].strip())
                elif href.lower().startswith("tel:"):
                    extra_contacts.append(href[4:].split("?")[0].strip())
            header_txt = " ".join(h.get_text(" ", strip=True) for h in soup.select("header"))
            if header_txt:
                extra_contacts.extend(extract_emails(header_txt))
                extra_contacts.extend(extract_phones(header_txt))

        decompose_tags = ["script", "style", "noscript", "svg", "nav", "header"]
        if is_dir:
            decompose_tags.append("footer")
        for tag in soup(decompose_tags):
            tag.decompose()
        structured = _extract_structured_lines(soup)
        body_text = re.sub(r"[ \t\r\f\v]+", " ", soup.get_text("\n", strip=True))
        header_line = " ".join(dict.fromkeys(c for c in extra_contacts if c))
        if not is_dir and len(body_text) > 10500:
            # Keep both top content and bottom footer so long product catalogs never clip footer contacts
            body_text = f"{body_text[:10500]}\n{body_text[-3500:]}"
        parts = [p for p in (structured, jsonld_text, header_line, body_text) if p]
        return "\n".join(parts)[:15000]
    except Exception:
        return ""


async def _search_nominatim_outlets(company_name: str, location: str) -> list[CompanyCandidate]:
    """Query OpenStreetMap Nominatim for branches/outlets in a city or across India."""
    query_str = f"{company_name} {location}".strip() if location else f"{company_name} India"
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": query_str,
                    "format": "jsonv2",
                    "addressdetails": 1,
                    "limit": 15,
                },
                headers={"User-Agent": "RenukaCompanyLookupAssistant/1.0"},
            )
            if resp.status_code != 200:
                return []
            items = resp.json()
    except Exception:
        return []

    out: list[CompanyCandidate] = []
    loc_lower = location.lower().split(",")[0].strip() if location else ""
    for item in items if isinstance(items, list) else []:
        display_name = str(item.get("display_name", "")).strip()
        addr_obj = item.get("address", {}) or {}
        if loc_lower and loc_lower not in display_name.lower():
            continue

        resolved_city = (
            location
            or str(addr_obj.get("city") or addr_obj.get("town") or addr_obj.get("state_district") or addr_obj.get("state") or "").strip()
            or infer_location_from_text(display_name)
        )
        area = (
            addr_obj.get("suburb")
            or addr_obj.get("neighbourhood")
            or addr_obj.get("road")
            or addr_obj.get("city_district")
            or ""
        )
        base_name = str(item.get("name", "")).strip() or company_name
        label = f"{base_name} ({area})" if area and area.lower() not in base_name.lower() else base_name
        postcode = str(addr_obj.get("postcode", "")).strip()

        street_parts = [
            addr_obj.get("house_number", ""),
            addr_obj.get("road", ""),
            addr_obj.get("neighbourhood", ""),
            addr_obj.get("suburb", ""),
            addr_obj.get("city") or addr_obj.get("town") or resolved_city,
            addr_obj.get("state", ""),
        ]
        clean_addr = ", ".join(p for p in street_parts if p) or display_name[:180]

        out.append(
            CompanyCandidate(
                company_name=label,
                location=resolved_city,
                address=clean_addr[:200],
                pincode=postcode,
                source_url="https://www.openstreetmap.org",
                snippet=display_name[:200],
            )
        )
    return out


async def _search_gemini_grounded(
    company_name: str,
    location: str,
    state_name: str,
    state_code: str,
    target_gstin: str = "",
) -> list[CompanyCandidate]:
    """Use Gemini 2.5 Flash with native Google Search grounding for live GSTIN & contact lookup."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={settings.gemini_api_key}"
    )
    if target_gstin:
        gst_state = state_name or GST_STATE_CODE_MAP.get(target_gstin[:2], "")
        scope_line = (
            f"Search Google in real time for the exact Indian GSTIN '{target_gstin}'"
            f"{f' (State: {gst_state})' if gst_state else ''}.\n"
            f"Find the registered Trade Name / Legal Name, City (`location`), State, Principal Place of Business Address, "
            f"6-digit Pincode, PAN (`{target_gstin[2:12]}`), MSME/Udyam, and official contact person, phone, email, and website.\n"
            f"If it is a Proprietorship / Individual registration with a distinct Trade Name (e.g. Trade Name 'M/S SINGHAL STORES' vs proprietor 'RAJ NARAYAN SINGHAL'), put the Trade Name as `company_name` and the proprietor in `contact_person` (`contact_post='Proprietor'`).\n"
            f"IMPORTANT: Return ONLY the registered entity whose GSTIN is exactly '{target_gstin}' — NEVER substitute an affiliated company's GSTIN.\n"
        )
    elif location:
        state_hint = f" (GST State: {state_name}, code {state_code})" if state_name else ""
        scope_line = (
            f"Search Google in real time for '{company_name}' in '{location}'{state_hint}.\n"
            "IMPORTANT: If this brand/company has MULTIPLE outlets, branches, or distinct businesses with the same name "
            f"in '{location}', list ALL distinct outlets/branches (up to 12) as separate items in `candidates`, "
            "including the branch/area name in `company_name` (e.g. \"Domino's Pizza - Vijay Nagar\").\n"
        )
    else:
        scope_line = (
            f"Search Google in real time for all existing Indian companies, offices, state GSTIN registrations, "
            f"or city branches matching '{company_name}' across India.\n"
            "IMPORTANT: List up to 12 distinct options across different cities/states as separate items in `candidates`, "
            "setting each item's `location` to its specific city or state (e.g. 'Indore', 'Pune', 'Mumbai', 'Bengaluru').\n"
        )
    prompt = (
        f"{scope_line}"
        "For each candidate/outlet provide ONLY genuine, verified details found in search results (leave unknown fields as empty string \"\", NEVER invent):\n"
        "- company_name, location (city), state, address, pincode (6 digits), gstin (15 chars), pan_no (10 chars), msme_no (UDYAM/UAM if available),\n"
        "- contact_person, contact_post (designation/role if available), contact_number, email (official email), website (official company site, NOT directories).\n"
        "Return ONLY valid JSON matching:\n"
        '{"candidates": [{"company_name": "", "location": "", "state": "", "address": "", "pincode": "", "gstin": "", '
        '"pan_no": "", "msme_no": "", "contact_person": "", "contact_post": "", "contact_number": "", "email": "", "website": "", "source_url": "", "snippet": ""}]}'
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.1},
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        cand_obj = data["candidates"][0]
        raw_text = cand_obj["content"]["parts"][0]["text"]
        # Strip optional markdown code fences
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
        parsed = json.loads(cleaned)

        grounding_chunks = (
            cand_obj.get("groundingMetadata", {}).get("groundingChunks", []) or []
        )
        default_url = ""
        for ch in grounding_chunks:
            web_info = ch.get("web", {})
            if web_info.get("uri"):
                default_url = web_info["uri"]
                break

        out: list[CompanyCandidate] = []
        for raw in parsed.get("candidates", []):
            if not isinstance(raw, dict) or not raw.get("company_name"):
                continue
            cand_gst = str(raw.get("gstin", "")).strip().upper()
            if target_gstin:
                if cand_gst and cand_gst != target_gstin:
                    continue
                if not cand_gst:
                    cand_gst = target_gstin
            cand_loc = str(raw.get("location", location)).strip() or location
            cand_state = str(raw.get("state", "")).strip() or infer_state_from_location(cand_loc)[0] or GST_STATE_CODE_MAP.get(cand_gst[:2], "")
            cand_pan = str(raw.get("pan_no", "")).strip().upper() or (cand_gst[2:12] if len(cand_gst) == 15 else "")
            cand_name = str(raw.get("company_name", "")).strip()
            raw_web = str(raw.get("website", "")).strip()
            if raw_web and not raw_web.startswith("http"):
                raw_web = f"https://{raw_web}"
            clean_web = raw_web if is_company_website(raw_web, cand_name or company_name) else ""
            raw_email = str(raw.get("email", "")).strip().lower()
            clean_email = "" if (not raw_email or _is_directory_domain(raw_email)) else raw_email
            out.append(
                CompanyCandidate(
                    company_name=cand_name,
                    location=cand_loc,
                    state=cand_state,
                    address=str(raw.get("address", "")).strip(),
                    pincode=str(raw.get("pincode", "")).strip(),
                    gstin=cand_gst,
                    pan_no=cand_pan,
                    msme_no=str(raw.get("msme_no", "")).strip().upper(),
                    contact_person=str(raw.get("contact_person", "")).strip(),
                    contact_post=str(raw.get("contact_post", "")).strip(),
                    contact_number=str(raw.get("contact_number", "")).strip(),
                    email=clean_email,
                    website=clean_web,
                    source_url=str(raw.get("source_url", "")).strip() or default_url,
                    snippet=str(raw.get("snippet", "")).strip()[:220],
                )
            )
        return out
    except Exception:
        return []


class WebLookupService:
    """Searches live web sources and extracts verified company candidates."""

    async def search_company(
        self, company_name: str, location: str
    ) -> tuple[list[CompanyCandidate], str]:
        """
        Execute multi-angle live web queries (city GSTIN, state GSTIN, contact/pincode)
        and return extracted CompanyCandidate entries plus the provider name used.
        """
        provider = settings.active_search_provider()
        gst_hits = extract_gstins(company_name.upper())
        target_gstin = gst_hits[0] if gst_hits else ""
        state_name, state_code = infer_state_from_location(location)
        if target_gstin:
            state_code = target_gstin[:2]
            state_name = state_name or GST_STATE_CODE_MAP.get(state_code, "")

        if provider == "gemini_google_search":
            grounded = await _search_gemini_grounded(
                company_name, location, state_name, state_code, target_gstin=target_gstin
            )
            if grounded:
                return grounded, provider

        if target_gstin:
            # Fast-path: hit fast direct SSR GSTIN portals in parallel (~1-2s) before falling back to web search
            fast_urls = [
                f"https://piceapp.com/gst-number-search/{target_gstin}/",
                f"https://razorpay.com/gst-number-search/{target_gstin}/",
            ]
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
                fast_pages = await asyncio.gather(*(fetch_page_text(client, u) for u in fast_urls))
            fast_docs = [
                {"title": f"GSTIN {target_gstin}", "url": u, "snippet": "", "page_text": pt}
                for u, pt in zip(fast_urls, fast_pages)
                if pt
            ]
            if fast_docs:
                fast_cands = await self._extract_candidates(
                    company_name, location, state_name, state_code, fast_docs, target_gstin=target_gstin
                )
                if fast_cands and (fast_cands[0].address or fast_cands[0].pincode):
                    return fast_cands, provider

            queries = [f'"{target_gstin}"']
            osm_task = None
        elif location:
            gst_loc = state_name or location
            queries = [
                f"{company_name} {gst_loc} GSTIN",
                f"{company_name} {location}",
            ]
            osm_task = asyncio.create_task(_search_nominatim_outlets(company_name, location))
        else:
            queries = [
                f"{company_name} GSTIN India",
                f"{company_name} official website contact",
            ]
            osm_task = asyncio.create_task(_search_nominatim_outlets(company_name, location))

        if provider in {"tavily", "serper"}:
            batches = list(await asyncio.gather(*(run_web_search(q, max_results=5) for q in queries)))
        else:
            batches = []
            for q in queries:
                batches.append(await run_web_search(q, max_results=5))
        osm_candidates = await osm_task if osm_task is not None else []

        seen_keys: set[str] = set()
        raw_results: list[dict[str, str]] = []
        # Interleave results across queries so GST portals and official website/contact results both get fetched
        for group in zip_longest(*batches):
            for item in group:
                if not item:
                    continue
                key = f"{item.get('title', '').strip()}|{item.get('snippet', '')[:80]}"
                if not item.get("url") or key in seen_keys:
                    continue
                seen_keys.add(key)
                raw_results.append(item)

        if target_gstin:
            direct_urls = [
                f"https://piceapp.com/gst-number-search/{target_gstin}/",
                f"https://razorpay.com/gst-number-search/{target_gstin}/",
                f"https://gstserver.com/gst/{target_gstin}/",
            ]
            existing_urls = {r.get("url") for r in raw_results}
            direct_items = [
                {"title": f"GSTIN {target_gstin}", "url": du, "snippet": ""}
                for du in direct_urls
                if du not in existing_urls
            ]
            raw_results = direct_items + raw_results

        if not raw_results and not osm_candidates:
            return [], provider

        top_results = raw_results[:8]
        fetch_limit = 6
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
            pages = await asyncio.gather(
                *(fetch_page_text(client, item["url"]) for item in top_results[:fetch_limit])
            )
        pages.extend([""] * (len(top_results) - len(pages)))

        enriched_docs = [
            {
                "title": item["title"],
                "url": item["url"],
                "snippet": item["snippet"],
                "page_text": page_text,
            }
            for item, page_text in zip(top_results, pages)
        ]

        candidates = await self._extract_candidates(
            company_name, location, state_name, state_code, enriched_docs, target_gstin=target_gstin
        )
        # Share brand-level website, email, and state GSTIN across outlets/entries of the same company
        if len(candidates) > 1:
            shared_web = next((c.website for c in candidates if c.website), "")
            shared_email = next((c.email for c in candidates if c.email), "")
            shared_gst = next(
                (c.gstin for c in candidates if c.gstin and (not state_code or c.gstin.startswith(state_code))),
                "",
            )
            for c in candidates:
                if fuzz.token_sort_ratio(normalize_company_name(c.company_name), normalize_company_name(company_name)) >= 75:
                    if shared_web and not c.website:
                        c.website = shared_web
                    if shared_email and not c.email:
                        c.email = shared_email
                    if shared_gst and not c.gstin:
                        c.gstin = shared_gst
                        c.pan_no = c.pan_no or shared_gst[2:12]
        if osm_candidates:
            # Propagate state GSTIN from corporate web results onto OSM outlets that lack GSTIN
            shared_gstin = next(
                (c.gstin for c in candidates if c.gstin and (not state_code or c.gstin.startswith(state_code))),
                "",
            )
            if shared_gstin:
                for oc in osm_candidates:
                    if not oc.gstin:
                        oc.gstin = shared_gstin
            candidates = self._merge_candidates(
                osm_candidates + candidates,
                normalize_company_name(company_name),
                state_code,
            )
        return candidates, provider

    async def enrich_candidate(self, candidate: CompanyCandidate) -> CompanyCandidate:
        """Run targeted follow-up search to fill missing GSTIN/address/pincode/contact fields."""
        if (
            candidate.gstin
            and candidate.state
            and candidate.address
            and candidate.pincode
            and candidate.pan_no
            and candidate.contact_number
            and candidate.contact_person
            and candidate.email
            and candidate.website
        ):
            return candidate

        # 1. Inspect source_url only if core details are missing and it wasn't just parsed in search_company
        is_gst_portal = any(
            d in (candidate.source_url or "").lower()
            for d in ("piceapp.com", "razorpay.com", "gstserver.com", "knowyourgst.com", "gst.iadv.io")
        )
        if (
            candidate.source_url
            and candidate.source_url.startswith("http")
            and not is_gst_portal
            and not (candidate.gstin and candidate.address and candidate.pincode)
        ):
            async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
                page_txt = await fetch_page_text(client, candidate.source_url)
            if page_txt:
                self._fill_missing_from_text(
                    candidate, page_txt, allow_address=True, candidate_urls=[candidate.source_url]
                )

        # 1b. If an official website is already known, fetch it (+ its Contact page if needed)
        fetched_website = ""
        if candidate.website and (
            not candidate.email
            or not candidate.contact_number
            or not candidate.address
            or not candidate.pincode
        ):
            fetched_website = candidate.website
            await self._fetch_official_site_contacts(candidate, candidate.website)

        if not candidate.state:
            candidate.state = (
                infer_state_from_location(candidate.location)[0]
                or GST_STATE_CODE_MAP.get(candidate.gstin[:2], "")
            )
        if candidate.address and (
            not candidate.location
            or candidate.location.lower() in {"india", candidate.state.lower()}
        ):
            inferred_city = infer_location_from_text(
                candidate.address, candidate.gstin, address=candidate.address
            )
            if inferred_city and inferred_city.lower() != "india":
                candidate.location = inferred_city
        if not candidate.pan_no and len(candidate.gstin) == 15:
            candidate.pan_no = candidate.gstin[2:12]

        has_core = bool(candidate.gstin and candidate.address and candidate.pincode)
        if has_core and candidate.website and candidate.email and candidate.contact_number:
            return candidate
        if has_core and candidate.contact_number and candidate.email:
            return candidate

        state_name, _ = infer_state_from_location(candidate.location)
        loc_hint = candidate.location or state_name or candidate.state
        queries: list[str] = []
        if has_core:
            # Core GST/address/pincode already known: run one crisp query for website/contact/email
            queries.append(f"{candidate.company_name} {loc_hint} contact".strip())
        else:
            if not candidate.gstin:
                queries.append(f"{candidate.company_name} {state_name or loc_hint} GSTIN".strip())
            if (
                not candidate.contact_number
                or not candidate.pincode
                or not candidate.address
                or not candidate.website
                or not candidate.email
            ):
                queries.append(f"{candidate.company_name} {loc_hint} contact".strip())

        if not queries:
            return candidate

        results: list[dict[str, str]] = []
        if has_core:
            try:
                results = await asyncio.wait_for(
                    run_web_search(queries[0], max_results=4), timeout=7.0
                )
            except asyncio.TimeoutError:
                results = []
        else:
            for q in queries:
                results.extend(await run_web_search(q, max_results=4))
        results = results[:5]
        if not results:
            return candidate

        async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
            pages = await asyncio.gather(
                *(fetch_page_text(client, r["url"]) for r in results[:3])
            )
        pages.extend([""] * (len(results) - len(pages)))

        # Extract per-document so unrelated search snippets never bleed into address extraction
        for r, page_txt in zip(results, pages):
            urls_hint = [r["url"]] if r.get("url") else []
            if page_txt:
                self._fill_missing_from_text(
                    candidate, page_txt, allow_address=True, candidate_urls=urls_hint
                )
            self._fill_missing_from_text(
                candidate,
                f"{r['title']}\n{r['snippet']}",
                allow_address=False,
                candidate_urls=urls_hint,
            )
            if not candidate.source_url and r.get("url") and "mojeek.com/go/" not in r.get("url", ""):
                candidate.source_url = r["url"]

        # If search results revealed an official website we haven't fetched yet, fetch its footer/contact info
        if (
            candidate.website
            and candidate.website != fetched_website
            and (not candidate.email or not candidate.contact_number or not candidate.address)
        ):
            await self._fetch_official_site_contacts(candidate, candidate.website)

        if not candidate.state:
            candidate.state = (
                infer_state_from_location(candidate.location)[0]
                or GST_STATE_CODE_MAP.get(candidate.gstin[:2], "")
            )
        if candidate.address and (
            not candidate.location
            or candidate.location.lower() in {"india", candidate.state.lower()}
        ):
            inferred_city = infer_location_from_text(
                candidate.address, candidate.gstin, address=candidate.address
            )
            if inferred_city and inferred_city.lower() != "india":
                candidate.location = inferred_city
        if not candidate.pan_no and len(candidate.gstin) == 15:
            candidate.pan_no = candidate.gstin[2:12]

        return candidate

    async def _fetch_official_site_contacts(self, candidate: CompanyCandidate, site_url: str) -> None:
        """Fetch an official website and, if contacts are still missing, follow its Contact page links."""
        contact_links: list[str] = []
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
            site_txt = await fetch_page_text(client, site_url, contact_links_out=contact_links)
            if site_txt:
                self._fill_missing_from_text(
                    candidate, site_txt, allow_address=True, candidate_urls=[site_url]
                )
            if not candidate.email or not candidate.contact_number:
                target_links = contact_links[:2] or [
                    urljoin(site_url, "/contact"),
                    urljoin(site_url, "/contact-us"),
                ]
                sub_pages = await asyncio.gather(
                    *(fetch_page_text(client, cu) for cu in target_links)
                )
                for cu, ctxt in zip(target_links, sub_pages):
                    if ctxt:
                        self._fill_missing_from_text(
                            candidate, ctxt, allow_address=True, candidate_urls=[cu]
                        )

    @staticmethod
    def _fill_missing_from_text(
        candidate: CompanyCandidate,
        text: str,
        allow_address: bool = True,
        candidate_urls: list[str] | None = None,
    ) -> None:
        if not candidate.gstin:
            gstins = extract_gstins(text)
            if gstins:
                candidate.gstin = gstins[0]
        if not candidate.pan_no:
            pan = extract_pan(text, candidate.gstin)
            if pan:
                candidate.pan_no = pan
        if not candidate.msme_no:
            msme = extract_msme(text)
            if msme:
                candidate.msme_no = msme
        if not candidate.pincode:
            pins = extract_pincodes(text)
            if pins:
                candidate.pincode = pins[0]
        if allow_address and not candidate.address:
            addr = extract_address(text, candidate.location, candidate.pincode)
            if addr:
                candidate.address = addr
        if not candidate.contact_number:
            phones = extract_phones(text)
            if phones:
                candidate.contact_number = ", ".join(phones[:2])
        if not candidate.email:
            emails = extract_emails(text)
            if emails:
                brand_emails = [
                    e for e in emails
                    if is_company_website(f"https://{e.partition('@')[2]}", candidate.company_name)
                ]
                candidate.email = brand_emails[0] if brand_emails else emails[0]
        if not candidate.website:
            web = extract_website(text, candidate_urls, company_name=candidate.company_name)
            if web:
                candidate.website = web
        if not candidate.contact_person or not candidate.contact_post:
            cp, post = extract_contact_and_post(text)
            if not candidate.contact_person and cp:
                candidate.contact_person = cp
            if not candidate.contact_post and post:
                candidate.contact_post = post

    async def _extract_candidates(
        self,
        company_name: str,
        location: str,
        state_name: str,
        state_code: str,
        docs: list[dict[str, str]],
        target_gstin: str = "",
    ) -> list[CompanyCandidate]:
        """Use LLM extraction when configured, otherwise deterministic extractor + merger."""
        if settings.active_llm_provider() != "built-in-nlp":
            llm_candidates = await self._extract_with_llm(
                company_name, location, docs, target_gstin=target_gstin
            )
            if llm_candidates:
                return llm_candidates

        return self._extract_deterministic(
            company_name, location, state_name, state_code, docs, target_gstin=target_gstin
        )

    async def _extract_with_llm(
        self,
        company_name: str,
        location: str,
        docs: list[dict[str, str]],
        target_gstin: str = "",
    ) -> list[CompanyCandidate]:
        condensed = [
            {
                "title": d["title"],
                "url": d["url"],
                "snippet": d["snippet"],
                "text": d["page_text"][:2000],
            }
            for d in docs
        ]
        gst_rule = (
            f"0. EXACT GSTIN LOOKUP: Extract ONLY the registered entity for GSTIN '{target_gstin}' (use its Legal/Trade Name as `company_name`, NEVER the GSTIN string itself).\n"
            if target_gstin
            else ""
        )
        prompt = (
            f"Target query: company='{company_name}', location='{location}'.\n"
            "Analyze the live search documents below and extract distinct matching companies.\n"
            "RULES:\n"
            f"{gst_rule}"
            "1. Only use facts explicitly present in the documents; NEVER fabricate GSTIN, pincode, or phone.\n"
            "2. Merge documents that describe the exact same entity AND same outlet address/pincode into one object.\n"
            "3. Keep separate objects for EVERY distinct outlet, branch, or different company with that name at that location (up to 12).\n"
            '4. Return JSON: {"candidates": [{"company_name": "", "location": "", "state": "", "address": "", "pincode": "", "gstin": "", "pan_no": "", "msme_no": "", "contact_person": "", "contact_post": "", "contact_number": "", "email": "", "website": "", "source_url": "", "snippet": ""}]}.\n\n'
            f"Documents:\n{json.dumps(condensed, ensure_ascii=False)}"
        )
        res = await call_llm_json(prompt)
        if not isinstance(res, dict) or not isinstance(res.get("candidates"), list):
            return []

        out: list[CompanyCandidate] = []
        for raw in res["candidates"]:
            if not isinstance(raw, dict) or not raw.get("company_name"):
                continue
            cand_gst = str(raw.get("gstin", "")).strip().upper()
            if target_gstin:
                if cand_gst and cand_gst != target_gstin:
                    continue
                if not cand_gst:
                    cand_gst = target_gstin
            cand_loc = str(raw.get("location", location)).strip() or location
            cand_state = str(raw.get("state", "")).strip() or infer_state_from_location(cand_loc)[0] or GST_STATE_CODE_MAP.get(cand_gst[:2], "")
            cand_pan = str(raw.get("pan_no", "")).strip().upper() or (cand_gst[2:12] if len(cand_gst) == 15 else "")
            cand_name = str(raw.get("company_name", "")).strip()
            raw_web = str(raw.get("website", "")).strip()
            if raw_web and not raw_web.startswith("http"):
                raw_web = f"https://{raw_web}"
            clean_web = raw_web if is_company_website(raw_web, cand_name or company_name) else ""
            raw_email = str(raw.get("email", "")).strip().lower()
            clean_email = "" if (not raw_email or _is_directory_domain(raw_email)) else raw_email
            out.append(
                CompanyCandidate(
                    company_name=cand_name,
                    location=cand_loc,
                    state=cand_state,
                    address=str(raw.get("address", "")).strip(),
                    pincode=str(raw.get("pincode", "")).strip(),
                    gstin=cand_gst,
                    pan_no=cand_pan,
                    msme_no=str(raw.get("msme_no", "")).strip().upper(),
                    contact_person=str(raw.get("contact_person", "")).strip(),
                    contact_post=str(raw.get("contact_post", "")).strip(),
                    contact_number=str(raw.get("contact_number", "")).strip(),
                    email=clean_email,
                    website=clean_web,
                    source_url=str(raw.get("source_url", "")).strip(),
                    snippet=str(raw.get("snippet", "")).strip()[:220],
                )
            )
        return out

    def _extract_deterministic(
        self,
        company_name: str,
        location: str,
        state_name: str,
        state_code: str,
        docs: list[dict[str, str]],
        target_gstin: str = "",
    ) -> list[CompanyCandidate]:
        """Deterministic regex + state-aware scoring + smart candidate merger."""
        target_norm = normalize_company_name(company_name)
        loc_tokens = [t for t in re.split(r"[\s,]+", location.lower()) if len(t) >= 3]
        state_lower = state_name.lower()
        raw_candidates: list[CompanyCandidate] = []

        for doc in docs:
            combined = f"{doc['title']} {doc['snippet']} {doc['page_text']}"
            combined_lower = combined.lower()
            gstins = extract_gstins(combined)

            if target_gstin:
                if "gstserver.com" in doc["url"] and (
                    "invalid length or format" in combined_lower
                    or "the gst state code is invalid" in combined_lower
                    or "type of taxpayer: invalid" in combined_lower
                ):
                    continue
                url_gsts = extract_gstins(doc["url"].upper())
                if url_gsts and target_gstin not in url_gsts:
                    continue
                if target_gstin not in gstins:
                    continue
                has_loc = any(tok in combined_lower for tok in loc_tokens)
                gstins = [target_gstin]
            else:
                name_match_score = max(
                    fuzz.token_set_ratio(target_norm, normalize_company_name(doc["title"])),
                    fuzz.partial_ratio(target_norm, combined_lower),
                )
                if name_match_score < 65:
                    continue

                target_distinctive = [
                    w for w in target_norm.split()
                    if len(w) >= 3 and w not in GENERIC_BRAND_STOPWORDS
                ]
                if len(target_distinctive) >= 2:
                    doc_words = set(re.findall(r"[a-z0-9]{3,}", f"{doc['title']} {doc['snippet']}".lower()))
                    matched_dist = sum(
                        1
                        for tok in target_distinctive
                        if tok in combined_lower or any(fuzz.ratio(tok, dw) >= 82 for dw in doc_words)
                    )
                    if matched_dist < min(2, len(target_distinctive)):
                        continue

                has_loc = any(tok in combined_lower for tok in loc_tokens)
                has_state = bool(state_lower and state_lower in combined_lower)
                has_state_gst = bool(state_code and any(g.startswith(state_code) for g in gstins))

                # Must match either the city/location OR the mapped state/state-GSTIN
                if loc_tokens and not (has_loc or has_state or has_state_gst):
                    continue

                # If GSTINs exist and a specific state code is known, prefer matching state GSTINs
                if state_code and gstins:
                    state_gstins = [g for g in gstins if g.startswith(state_code)]
                    if state_gstins:
                        gstins = state_gstins
                    elif not has_loc:
                        # Skip GSTINs belonging strictly to other states if this doc doesn't even mention the city
                        gstins = []

            pincodes = extract_pincodes(combined)
            phones = extract_phones(combined)
            contact_person, contact_post = extract_contact_and_post(combined)
            emails = extract_emails(combined)
            msme_val = extract_msme(combined)
            pin_val = pincodes[0] if pincodes else ""
            gst_first = gstins[0] if gstins else ""
            pan_val = extract_pan(combined, gst_first)
            url_clean = "" if "mojeek.com/go/" in doc["url"] else doc["url"]
            name_src = doc["page_text"] or combined
            trade_name = _extract_labeled_name(name_src, r"Trade Name|Business Name")
            legal_name = _extract_labeled_name(
                name_src, r"Legal Name(?: of Business)?|Tax\s*Payer Name|Company Name|Name"
            )
            headline_match = re.search(
                r"GST Number (?:of|for) ([A-Z0-9&.,'()\-/ ]{3,90}?) is [0-9]{2}[A-Z]{5}",
                combined,
            )
            headline_name = headline_match.group(1).strip(" .,-|") if headline_match else ""
            is_proprietorship = (
                (len(pan_val) == 10 and pan_val[3] == "P")
                or "proprietorship" in combined_lower
                or "individual/person" in combined_lower
            )
            if is_proprietorship and trade_name:
                biz_name = trade_name
                if (
                    not contact_person
                    and legal_name
                    and legal_name.lower() != trade_name.lower()
                    and 2 <= len(legal_name.split()) <= 4
                    and not re.search(
                        r"\d|\b(?:pvt|ltd|limited|llp|stores?|traders?|enterprises?)\b",
                        legal_name,
                        flags=re.IGNORECASE,
                    )
                ):
                    contact_person = legal_name.title()
                    contact_post = "Proprietor"
            elif is_proprietorship and headline_name and not legal_name:
                biz_name = headline_name
            else:
                biz_name = legal_name or trade_name or headline_name
            title_clean = biz_name or _clean_page_title(doc["title"], company_name)
            if target_gstin and title_clean == company_name:
                if doc["page_text"]:
                    pipe_match = re.search(
                        rf"{re.escape(target_gstin)}\s*\|\s*([^|\n]{{3,80}})\|",
                        doc["page_text"],
                    )
                    if pipe_match:
                        title_clean = pipe_match.group(1).strip()
                if title_clean == company_name and not doc["page_text"] and not doc["snippet"]:
                    continue
            web_val = extract_website(
                combined, [url_clean] if url_clean else None, company_name=title_clean
            ) or (
                extract_website(combined, [url_clean] if url_clean else None, company_name=company_name)
                if not target_gstin
                else ""
            )
            brand_emails = [
                e
                for e in emails
                if is_company_website(f"https://{e.partition('@')[2]}", title_clean)
            ]
            email_val = brand_emails[0] if brand_emails else (emails[0] if emails else "")

            # Prefer extracting address from the structured fetched page text before snippets
            addr_val = ""
            if doc["page_text"]:
                addr_val = extract_address(doc["page_text"], location, pin_val)
            if not addr_val:
                addr_val = extract_address(doc["snippet"], location, pin_val)

            resolved_loc = location or infer_location_from_text(
                combined, gst_first, address=addr_val
            )
            loc_state = infer_state_from_location(resolved_loc)[0]
            gst_state = GST_STATE_CODE_MAP.get(gst_first[:2], "") if gst_first else ""
            if target_gstin and gst_state and loc_state and loc_state != gst_state:
                # Wrong-state address/city leaked from an affiliate or footer link; ignore conflicting location
                resolved_loc = gst_state
                addr_val = ""
                pin_val = ""
            resolved_state = (
                gst_state
                if target_gstin and gst_state
                else (loc_state or gst_state or state_name)
            )

            if not (gstins or pincodes or phones or contact_person or addr_val or emails or web_val):
                continue

            # Check if a single store-locator/directory page lists multiple distinct outlets
            multi_outlets = (
                []
                if target_gstin
                else self._split_multi_outlet_doc(company_name, resolved_loc, doc, gst_first)
            )
            if len(multi_outlets) > 1:
                raw_candidates.extend(multi_outlets)
                continue

            if len(gstins) > 1:
                for g in gstins[:8]:
                    cand_loc = location or infer_location_from_text(combined, g)
                    cand_state = infer_state_from_location(cand_loc)[0] or GST_STATE_CODE_MAP.get(g[:2], "")
                    raw_candidates.append(
                        CompanyCandidate(
                            company_name=title_clean,
                            location=cand_loc,
                            state=cand_state,
                            address=addr_val,
                            pincode=pin_val,
                            gstin=g,
                            pan_no=extract_pan(combined, g),
                            msme_no=msme_val,
                            contact_person=contact_person,
                            contact_post=contact_post,
                            contact_number=", ".join(phones[:2]),
                            email=email_val,
                            website=web_val,
                            source_url=url_clean,
                            snippet=doc["snippet"][:200],
                        )
                    )
            else:
                raw_candidates.append(
                    CompanyCandidate(
                        company_name=title_clean,
                        location=resolved_loc,
                        state=resolved_state,
                        address=addr_val,
                        pincode=pin_val,
                        gstin=gst_first,
                        pan_no=pan_val,
                        msme_no=msme_val,
                        contact_person=contact_person,
                        contact_post=contact_post,
                        contact_number=", ".join(phones[:2]),
                        email=email_val,
                        website=web_val,
                        source_url=url_clean,
                        snippet=doc["snippet"][:200],
                    )
                )

        return self._merge_candidates(raw_candidates, target_norm, state_code)

    def _split_multi_outlet_doc(
        self,
        company_name: str,
        location: str,
        doc: dict[str, str],
        shared_gstin: str = "",
    ) -> list[CompanyCandidate]:
        """Extract multiple outlets when a store locator or directory page lists several addresses."""
        page_text = doc.get("page_text") or ""
        if not page_text:
            return []

        url_clean = "" if "mojeek.com/go/" in doc["url"] else doc["url"]
        outlets: list[CompanyCandidate] = []
        seen_addrs: set[str] = set()

        for line in page_text.splitlines():
            line_clean = line.strip()
            if len(line_clean) < 18:
                continue
            loc_word = location.lower().split(",")[0].strip()
            has_street = bool(
                re.search(
                    r"\b(?:Address|Shop|Plot|Floor|Road|Marg|Nagar|Square|Plaza|Mall|Tower|Colony|Palasia|Market|Sector|Phase|Block)\b",
                    line_clean,
                    flags=re.IGNORECASE,
                )
            )
            if not has_street:
                continue
            if loc_word and loc_word not in line_clean.lower() and not extract_pincodes(line_clean):
                continue

            addr = extract_address(line_clean, location, "")
            if not addr:
                continue
            addr_key = re.sub(r"[^a-z0-9]", "", addr.lower())[:35]
            if not addr_key or addr_key in seen_addrs:
                continue
            seen_addrs.add(addr_key)

            pins = extract_pincodes(line_clean)
            phones = extract_phones(line_clean)
            outlets.append(
                CompanyCandidate(
                    company_name=company_name.title(),
                    location=location,
                    address=addr,
                    pincode=pins[0] if pins else "",
                    gstin=shared_gstin,
                    contact_number=", ".join(phones[:2]),
                    source_url=url_clean,
                    snippet=line_clean[:180],
                )
            )
        return outlets[:12]

    def _merge_candidates(
        self, candidates: list[CompanyCandidate], target_norm: str, state_code: str
    ) -> list[CompanyCandidate]:
        """Merge fragments belonging to the same outlet while preserving distinct outlets and firms."""
        merged: list[CompanyCandidate] = []
        for cand in candidates:
            matched: CompanyCandidate | None = None
            cand_norm = normalize_company_name(cand.company_name)
            cand_addr = re.sub(r"[^a-z0-9\s]", " ", cand.address.lower()).strip()

            for existing in merged:
                ex_norm = normalize_company_name(existing.company_name)
                ex_addr = re.sub(r"[^a-z0-9\s]", " ", existing.address.lower()).strip()

                addr_conflict = (
                    bool(cand_addr and ex_addr)
                    and fuzz.token_set_ratio(cand_addr, ex_addr) < 65
                )
                pin_conflict = bool(cand.pincode and existing.pincode and cand.pincode != existing.pincode)
                generic_locs = {"", "india", cand.state.lower(), existing.state.lower()}
                loc_conflict = bool(
                    cand.location
                    and existing.location
                    and cand.location.lower() != existing.location.lower()
                    and cand.location.lower() not in generic_locs
                    and existing.location.lower() not in generic_locs
                )

                # Same exact GSTIN with compatible pincode and location is the same registration
                if cand.gstin and existing.gstin and cand.gstin == existing.gstin and not pin_conflict and (not loc_conflict or not addr_conflict):
                    matched = existing
                    break

                # Never merge distinct outlets/branches across different cities, addresses, or pincodes
                if addr_conflict or pin_conflict or loc_conflict:
                    continue

                if cand.gstin and existing.gstin:
                    if cand.gstin == existing.gstin:
                        matched = existing
                        break
                    continue

                same_name = (
                    fuzz.token_sort_ratio(cand_norm, ex_norm) >= 82
                    or (
                        fuzz.token_set_ratio(target_norm, cand_norm) >= 85
                        and fuzz.token_set_ratio(target_norm, ex_norm) >= 85
                    )
                )
                if same_name:
                    matched = existing
                    break

            if matched is None:
                merged.append(cand)
            else:
                if (not matched.location or matched.location.lower() in {"india", matched.state.lower()}) and cand.location and cand.location.lower() not in {"india", cand.state.lower()}:
                    matched.location = cand.location
                if extract_gstins(matched.company_name.upper()) and not extract_gstins(cand.company_name.upper()):
                    matched.company_name = cand.company_name
                if (
                    cand.contact_person
                    and cand.contact_post == "Proprietor"
                    and matched.company_name.lower() == cand.contact_person.lower()
                ):
                    matched.company_name = cand.company_name
                if not matched.gstin and cand.gstin:
                    matched.gstin = cand.gstin
                if not matched.state and cand.state:
                    matched.state = cand.state
                if not matched.pan_no and cand.pan_no:
                    matched.pan_no = cand.pan_no
                if not matched.msme_no and cand.msme_no:
                    matched.msme_no = cand.msme_no
                if not matched.address and cand.address:
                    matched.address = cand.address
                elif cand.address and len(cand.address) > len(matched.address):
                    matched.address = cand.address
                if not matched.pincode and cand.pincode:
                    matched.pincode = cand.pincode
                if not matched.contact_person and cand.contact_person:
                    matched.contact_person = cand.contact_person
                if not matched.contact_post and cand.contact_post:
                    matched.contact_post = cand.contact_post
                if not matched.contact_number and cand.contact_number:
                    matched.contact_number = cand.contact_number
                if not matched.email and cand.email:
                    matched.email = cand.email
                if not matched.website and cand.website:
                    matched.website = cand.website
                if not matched.source_url and cand.source_url:
                    matched.source_url = cand.source_url

        merged.sort(
            key=lambda c: (
                bool(c.address),
                bool(state_code and c.gstin.startswith(state_code)),
                bool(c.gstin),
                bool(c.contact_number),
                bool(c.pincode),
                bool(c.contact_person),
            ),
            reverse=True,
        )
        return merged[:12]
