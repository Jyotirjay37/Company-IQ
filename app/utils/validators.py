"""Normalization, GSTIN checksum validation, Indian state mapping, and entity/regex extractors."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from rapidfuzz import fuzz

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_REGEX = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
PINCODE_REGEX = re.compile(r"(?<!\d)([1-9][0-9]{5})(?!\d)")
MOBILE_REGEX = re.compile(r"(?<!\d)(?:\+91[\s\-]?|0)?([6-9][0-9]{4}[\s\-]?[0-9]{5})\b")
LANDLINE_REGEX = re.compile(
    r"(?:\+91[\s\-]?)?\b(0?[1-9][0-9]{1,3}[\s\-][0-9]{6,8})\b"
)
TOLLFREE_REGEX = re.compile(r"\b(1800[\s\-]?[0-9]{3,4}[\s\-]?[0-9]{3,4})\b")

LEGAL_SUFFIXES = (
    r"private\s+limited",
    r"pvt\.?\s*ltd\.?",
    r"public\s+limited",
    r"limited",
    r"ltd\.?",
    r"llp",
    r"inc\.?",
    r"corp\.?",
    r"corporation",
    r"co\.?",
)
SUFFIX_PATTERN = re.compile(
    r"\b(?:" + "|".join(LEGAL_SUFFIXES) + r")\b", flags=re.IGNORECASE
)

CONTACT_PERSON_PATTERNS = [
    re.compile(
        r"(?:contact\s*person|key\s*person|proprietor|director|partner|owner|authorised\s*signatory|authorized\s*signatory|contact\s*name)\s*[:\-–]\s*(?:mr\.?|ms\.?|mrs\.?|shri)?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z\.]+){0,3})",
        flags=re.IGNORECASE,
    ),
]

# Major Indian cities/states mapped to (State Name, 2-digit GST State Code)
CITY_STATE_MAP: dict[str, tuple[str, str]] = {
    "mumbai": ("Maharashtra", "27"),
    "pune": ("Maharashtra", "27"),
    "nagpur": ("Maharashtra", "27"),
    "nashik": ("Maharashtra", "27"),
    "thane": ("Maharashtra", "27"),
    "navi mumbai": ("Maharashtra", "27"),
    "aurangabad": ("Maharashtra", "27"),
    "kolhapur": ("Maharashtra", "27"),
    "solapur": ("Maharashtra", "27"),
    "pimpri": ("Maharashtra", "27"),
    "chinchwad": ("Maharashtra", "27"),
    "chakan": ("Maharashtra", "27"),
    "maharashtra": ("Maharashtra", "27"),
    "indore": ("Madhya Pradesh", "23"),
    "bhopal": ("Madhya Pradesh", "23"),
    "jabalpur": ("Madhya Pradesh", "23"),
    "gwalior": ("Madhya Pradesh", "23"),
    "ujjain": ("Madhya Pradesh", "23"),
    "madhya pradesh": ("Madhya Pradesh", "23"),
    "delhi": ("Delhi", "07"),
    "new delhi": ("Delhi", "07"),
    "gurugram": ("Haryana", "06"),
    "gurgaon": ("Haryana", "06"),
    "faridabad": ("Haryana", "06"),
    "panipat": ("Haryana", "06"),
    "haryana": ("Haryana", "06"),
    "noida": ("Uttar Pradesh", "09"),
    "greater noida": ("Uttar Pradesh", "09"),
    "ghaziabad": ("Uttar Pradesh", "09"),
    "lucknow": ("Uttar Pradesh", "09"),
    "kanpur": ("Uttar Pradesh", "09"),
    "agra": ("Uttar Pradesh", "09"),
    "varanasi": ("Uttar Pradesh", "09"),
    "uttar pradesh": ("Uttar Pradesh", "09"),
    "bengaluru": ("Karnataka", "29"),
    "bangalore": ("Karnataka", "29"),
    "mysuru": ("Karnataka", "29"),
    "mysore": ("Karnataka", "29"),
    "mangalore": ("Karnataka", "29"),
    "hubli": ("Karnataka", "29"),
    "karnataka": ("Karnataka", "29"),
    "chennai": ("Tamil Nadu", "33"),
    "coimbatore": ("Tamil Nadu", "33"),
    "madurai": ("Tamil Nadu", "33"),
    "trichy": ("Tamil Nadu", "33"),
    "tamil nadu": ("Tamil Nadu", "33"),
    "hyderabad": ("Telangana", "36"),
    "secunderabad": ("Telangana", "36"),
    "telangana": ("Telangana", "36"),
    "visakhapatnam": ("Andhra Pradesh", "37"),
    "vijayawada": ("Andhra Pradesh", "37"),
    "andhra pradesh": ("Andhra Pradesh", "37"),
    "ahmedabad": ("Gujarat", "24"),
    "surat": ("Gujarat", "24"),
    "vadodara": ("Gujarat", "24"),
    "rajkot": ("Gujarat", "24"),
    "gujarat": ("Gujarat", "24"),
    "jaipur": ("Rajasthan", "08"),
    "udaipur": ("Rajasthan", "08"),
    "jodhpur": ("Rajasthan", "08"),
    "kota": ("Rajasthan", "08"),
    "rajasthan": ("Rajasthan", "08"),
    "kolkata": ("West Bengal", "19"),
    "howrah": ("West Bengal", "19"),
    "west bengal": ("West Bengal", "19"),
    "kochi": ("Kerala", "32"),
    "thiruvananthapuram": ("Kerala", "32"),
    "kerala": ("Kerala", "32"),
    "chandigarh": ("Chandigarh", "04"),
    "ludhiana": ("Punjab", "03"),
    "amritsar": ("Punjab", "03"),
    "punjab": ("Punjab", "03"),
    "patna": ("Bihar", "10"),
    "bihar": ("Bihar", "10"),
    "bhubaneswar": ("Odisha", "21"),
    "odisha": ("Odisha", "21"),
    "raipur": ("Chhattisgarh", "22"),
    "chhattisgarh": ("Chhattisgarh", "22"),
    "ranchi": ("Jharkhand", "20"),
    "jharkhand": ("Jharkhand", "20"),
    "guwahati": ("Assam", "18"),
    "assam": ("Assam", "18"),
    "dehradun": ("Uttarakhand", "05"),
    "uttarakhand": ("Uttarakhand", "05"),
    "goa": ("Goa", "30"),
    "panaji": ("Goa", "30"),
    "dewas": ("Madhya Pradesh", "23"),
    "pithampur": ("Madhya Pradesh", "23"),
    "ratlam": ("Madhya Pradesh", "23"),
    "satna": ("Madhya Pradesh", "23"),
    "rewa": ("Madhya Pradesh", "23"),
    "sagar": ("Madhya Pradesh", "23"),
    "katni": ("Madhya Pradesh", "23"),
    "bhilai": ("Chhattisgarh", "22"),
    "bilaspur": ("Chhattisgarh", "22"),
    "jamshedpur": ("Jharkhand", "20"),
    "dhanbad": ("Jharkhand", "20"),
    "cuttack": ("Odisha", "21"),
    "rourkela": ("Odisha", "21"),
    "siliguri": ("West Bengal", "19"),
    "durgapur": ("West Bengal", "19"),
    "asansol": ("West Bengal", "19"),
    "jalandhar": ("Punjab", "03"),
    "patiala": ("Punjab", "03"),
    "bikaner": ("Rajasthan", "08"),
    "ajmer": ("Rajasthan", "08"),
    "alwar": ("Rajasthan", "08"),
    "bhiwadi": ("Rajasthan", "08"),
    "prayagraj": ("Uttar Pradesh", "09"),
    "allahabad": ("Uttar Pradesh", "09"),
    "bareilly": ("Uttar Pradesh", "09"),
    "aligarh": ("Uttar Pradesh", "09"),
    "moradabad": ("Uttar Pradesh", "09"),
    "gorakhpur": ("Uttar Pradesh", "09"),
    "jhansi": ("Uttar Pradesh", "09"),
    "mathura": ("Uttar Pradesh", "09"),
    "haridwar": ("Uttarakhand", "05"),
    "roorkee": ("Uttarakhand", "05"),
    "haldwani": ("Uttarakhand", "05"),
    "rudrapur": ("Uttarakhand", "05"),
    "ambala": ("Haryana", "06"),
    "karnal": ("Haryana", "06"),
    "hisar": ("Haryana", "06"),
    "rohtak": ("Haryana", "06"),
    "sonipat": ("Haryana", "06"),
    "baddi": ("Himachal Pradesh", "02"),
    "solan": ("Himachal Pradesh", "02"),
    "shimla": ("Himachal Pradesh", "02"),
    "anand": ("Gujarat", "24"),
    "bharuch": ("Gujarat", "24"),
    "bhavnagar": ("Gujarat", "24"),
    "jamnagar": ("Gujarat", "24"),
    "gandhinagar": ("Gujarat", "24"),
    "vapi": ("Gujarat", "24"),
    "ankleshwar": ("Gujarat", "24"),
    "morbi": ("Gujarat", "24"),
    "valsad": ("Gujarat", "24"),
    "navsari": ("Gujarat", "24"),
    "jalgaon": ("Maharashtra", "27"),
    "amravati": ("Maharashtra", "27"),
    "akola": ("Maharashtra", "27"),
    "nanded": ("Maharashtra", "27"),
    "sangli": ("Maharashtra", "27"),
    "satara": ("Maharashtra", "27"),
    "ahmednagar": ("Maharashtra", "27"),
    "latur": ("Maharashtra", "27"),
    "dhule": ("Maharashtra", "27"),
    "hosur": ("Tamil Nadu", "33"),
    "salem": ("Tamil Nadu", "33"),
    "erode": ("Tamil Nadu", "33"),
    "tiruppur": ("Tamil Nadu", "33"),
    "vellore": ("Tamil Nadu", "33"),
    "tirunelveli": ("Tamil Nadu", "33"),
    "thanjavur": ("Tamil Nadu", "33"),
    "kozhikode": ("Kerala", "32"),
    "thrissur": ("Kerala", "32"),
    "kollam": ("Kerala", "32"),
    "belagavi": ("Karnataka", "29"),
    "ballari": ("Karnataka", "29"),
    "davanagere": ("Karnataka", "29"),
    "shivamogga": ("Karnataka", "29"),
    "tumakuru": ("Karnataka", "29"),
    "udupi": ("Karnataka", "29"),
    "warangal": ("Telangana", "36"),
    "guntur": ("Andhra Pradesh", "37"),
    "nellore": ("Andhra Pradesh", "37"),
    "kurnool": ("Andhra Pradesh", "37"),
    "rajahmundry": ("Andhra Pradesh", "37"),
    "tirupati": ("Andhra Pradesh", "37"),
    "kakinada": ("Andhra Pradesh", "37"),
    "puducherry": ("Puducherry", "34"),
    "pondicherry": ("Puducherry", "34"),
}


def infer_state_from_location(location: str) -> tuple[str, str]:
    """Return (State Name, 2-digit GST State Code) for a known Indian city/state."""
    loc_lower = location.lower()
    for key in sorted(CITY_STATE_MAP.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", loc_lower):
            return CITY_STATE_MAP[key]
    return "", ""


GST_STATE_CODE_MAP: dict[str, str] = {
    code: state for state, code in {v[0]: v[1] for v in CITY_STATE_MAP.values()}.items()
}


def infer_location_from_text(text: str, gstin: str = "", address: str = "") -> str:
    """Infer city (preferred) or GST state name from fetched address/text/GSTIN when user omitted location."""
    def _find_city(haystack: str) -> str:
        low = haystack.lower()
        for key in sorted(CITY_STATE_MAP.keys(), key=len, reverse=True):
            state_name, _ = CITY_STATE_MAP[key]
            if key != state_name.lower() and re.search(rf"\b{re.escape(key)}\b", low):
                return key.title()
        return ""

    if address:
        city = _find_city(address)
        if city:
            return city

    city_label = re.search(r"(?:City|District|Town)\s*:\s*([A-Za-z][A-Za-z\s]{2,30})", text, flags=re.IGNORECASE)
    if city_label:
        cand = _find_city(city_label.group(1))
        if cand:
            return cand

    city = _find_city(text)
    if city:
        return city

    text_lower = text.lower()
    for key in sorted(CITY_STATE_MAP.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", text_lower):
            return CITY_STATE_MAP[key][0]
    code = gstin.strip()[:2]
    if code in GST_STATE_CODE_MAP:
        return GST_STATE_CODE_MAP[code]
    return "India"


def normalize_company_name(name: str) -> str:
    """Normalize company name for deduplication by stripping legal suffixes and punctuation."""
    cleaned = SUFFIX_PATTERN.sub(" ", name.lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_location(location: str) -> str:
    """Normalize location string for consistent matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", location.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def verify_gstin_checksum(gstin: str) -> bool:
    """Validate Indian 15-character GSTIN format and Mod-36 check digit."""
    code = gstin.strip().upper()
    if not GSTIN_REGEX.fullmatch(code):
        return False
    state_code = int(code[:2])
    if state_code < 1 or state_code > 38:
        return False

    factor = 1
    total = 0
    for ch in code[:14]:
        val = GSTIN_CHARS.index(ch)
        prod = val * factor
        total += (prod // 36) + (prod % 36)
        factor = 2 if factor == 1 else 1
    check_val = (36 - (total % 36)) % 36
    return GSTIN_CHARS[check_val] == code[14]


def extract_gstins(text: str) -> list[str]:
    """Extract unique GSTINs from text, prioritizing checksum-valid ones."""
    upper_text = text.upper()
    raw_matches = GSTIN_REGEX.findall(upper_text)
    seen: set[str] = set()
    valid: list[str] = []
    fallback: list[str] = []
    for m in raw_matches:
        if m in seen:
            continue
        seen.add(m)
        if verify_gstin_checksum(m):
            valid.append(m)
        else:
            fallback.append(m)
    return valid + fallback


def extract_pincodes(text: str) -> list[str]:
    """Extract 6-digit Indian postal PIN codes while avoiding phone/GSTIN digits."""
    scrubbed = GSTIN_REGEX.sub(" ", text.upper())
    scrubbed = MOBILE_REGEX.sub(" ", scrubbed)
    seen: list[str] = []
    for match in PINCODE_REGEX.findall(scrubbed):
        if match not in seen:
            seen.append(match)
    return seen


def extract_phones(text: str) -> list[str]:
    """Extract formatted Indian mobile, landline, and toll-free numbers."""
    scrubbed = GSTIN_REGEX.sub(" ", text.upper())
    results: list[str] = []
    for m in MOBILE_REGEX.findall(scrubbed):
        digits = re.sub(r"\D", "", m)
        if len(digits) == 10:
            formatted = f"+91 {digits}"
            if formatted not in results:
                results.append(formatted)
    for m in LANDLINE_REGEX.findall(scrubbed):
        digits = re.sub(r"\D", "", m)
        if 9 <= len(digits) <= 12:
            cleaned = re.sub(r"\s+", "-", m.strip())
            if cleaned not in results:
                results.append(cleaned)
    for m in TOLLFREE_REGEX.findall(scrubbed):
        digits = re.sub(r"\D", "", m)
        if digits in {"18001034786", "18001200232", "18001200456"}:
            continue
        cleaned = re.sub(r"\s+", "-", m.strip())
        if cleaned not in results:
            results.append(cleaned)
    return results


def extract_contact_person(text: str) -> str:
    """Extract a probable contact person / director name from labeled text."""
    person, _ = extract_contact_and_post(text)
    return person


DESIGNATION_LABELS = (
    r"Managing\s+Director",
    r"Whole[\-\s]?Time\s+Director",
    r"Executive\s+Director",
    r"Authorized\s+Signatory",
    r"Authorised\s+Signatory",
    r"Contact\s+Person",
    r"Key\s+Person",
    r"Proprietor",
    r"Director",
    r"Partner",
    r"Founder",
    r"Co-Founder",
    r"Chairman",
    r"Manager",
    r"Owner",
    r"CEO",
    r"CFO",
    r"COO",
    r"MD",
)
DESIGNATION_GROUP = "|".join(DESIGNATION_LABELS)

PERSON_WITH_LABEL_REGEX = re.compile(
    rf"\b({DESIGNATION_GROUP})[ \t]*[:\-–][ \t]*(?:mr\.?|ms\.?|mrs\.?|shri|smt\.?)?[ \t]*([A-Z][a-z]+(?:[ \t]+[A-Z][a-z\.]+){{1,3}})\b",
    flags=re.IGNORECASE,
)
PERSON_PAREN_REGEX = re.compile(
    rf"\b([A-Z][a-z]+(?:[ \t]+[A-Z][a-z\.]+){{1,3}})[ \t]*[\(\-–][ \t]*({DESIGNATION_GROUP})\)?",
    flags=re.IGNORECASE,
)

BAD_PERSON_WORDS = {
    "private", "limited", "ltd", "llp", "india", "indore", "pune", "mumbai",
    "delhi", "madhya", "pradesh", "maharashtra", "karnataka", "haryana",
    "details", "particulars", "address", "pincode", "entity", "type", "regular",
    "status", "active", "inactive", "unknown", "not", "available", "listed",
    "company", "enterprises", "industries", "solutions", "technologies",
    "administrative", "expenses", "transfer", "order", "department", "office",
    "gstin", "business", "taxpayer", "jurisdiction", "centre", "state",
    "data", "generally", "showed", "stage", "section", "page", "table", "credit",
}

PAN_LABELED_REGEX = re.compile(
    r"(?:PAN(?:\s*No\.?|\s*Number)?|Permanent\s*Account\s*Number)\s*[:\-–]?\s*([A-Z]{3}[PCHABGJLFT][A-Z][0-9]{4}[A-Z])\b",
    flags=re.IGNORECASE,
)
UDYAM_REGEX = re.compile(r"\b(UDYAM-[A-Z]{2}-\d{2}-\d{7})\b", flags=re.IGNORECASE)
UAM_LABELED_REGEX = re.compile(
    r"(?:MSME|Udyam|UAM|Udyog\s*Aadhaar)\s*(?:No\.?|Number|Reg(?:istration)?\.?)?\s*[:\-–]?\s*([A-Z]{2}\d{2}[A-Z]\d{7})\b",
    flags=re.IGNORECASE,
)
EMAIL_REGEX = re.compile(r"\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b")
WEBSITE_LABELED_REGEX = re.compile(
    r"(?:Website|Web\s*URL|Official\s*Site|URL)\s*[:\-–]\s*(https?://[^\s<>\"]+|www\.[^\s<>\"]+)",
    flags=re.IGNORECASE,
)

DIRECTORY_DOMAINS = {
    "knowyourgst.com", "cleartax.in", "mastersindia.co", "zaubacorp.com",
    "tofler.in", "indiamart.com", "justdial.com", "tradeindia.com",
    "sulekha.com", "easyleadz.com", "falconebiz.com", "gstverify.co.in",
    "openstreetmap.org", "wikipedia.org", "facebook.com", "linkedin.com",
    "instagram.com", "youtube.com", "twitter.com", "x.com", "mojeek.com",
    "bing.com", "google.com", "duckduckgo.com", "ambitionbox.com",
    "glassdoor.co.in", "glassdoor.com", "magicpin.in", "zomato.com", "swiggy.com",
    "webindia123.com", "indiafilings.com", "vakilsearch.com", "companycheck.in",
    "piceapp.com", "razorpay.com", "gstserver.com", "infobel.com", "findgst.in", "gstportal.in", "signalhire.com",
    "dnb.com", "zoominfo.com", "example.com", "w3.org", "timesofindia.com",
    "indiatimes.com", "hindustantimes.com", "economictimes.com", "moneycontrol.com",
    "livemint.com", "ndtv.com", "naukri.com", "indeed.com", "shine.com",
    "foundit.in", "tripadvisor.in", "tripadvisor.com", "yelp.com", "mappls.com",
    "exportersindia.com", "yellowpages.in", "blogspot.com", "wordpress.com",
    "medium.com", "github.com", "quora.com", "reddit.com", "pinterest.com",
    "gov.in", "nic.in",
}

GENERIC_BRAND_STOPWORDS = {
    "pvt", "ltd", "limited", "private", "llp", "inc", "corp", "corporation",
    "co", "company", "india", "group", "m", "s", "ms", "enterprises",
    "enterprise", "industries", "industry", "traders", "trading", "services",
    "service", "solutions", "solution", "technologies", "technology",
    "tech", "systems", "products", "exports", "imports", "associates",
    "international", "global", "holdings", "ventures", "consultants",
    "store", "stores", "shop", "center", "centre",
}


_WEBMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "yahoo.co.in", "hotmail.com", "outlook.com",
    "live.com", "rediffmail.com", "icloud.com", "protonmail.com", "proton.me",
    "aol.com", "zoho.com", "yandex.com", "gmx.com", "mail.com",
}

_BRAND_ABBREV: dict[str, tuple[str, ...]] = {
    "engineering": ("engineering", "engg", "eng"),
    "engineers": ("engineers", "engineer", "engg"),
    "technologies": ("technologies", "technology", "tech"),
    "technology": ("technology", "tech"),
    "pharmaceuticals": ("pharmaceuticals", "pharma"),
    "solutions": ("solutions", "sol"),
    "industries": ("industries", "ind"),
    "international": ("international", "intl"),
    "infotech": ("infotech", "info", "it"),
    "softec": ("softec", "softech", "softtec"),
    "softtec": ("softtec", "softec", "softech"),
    "softech": ("softech", "softec", "softtec"),
}


def _is_directory_domain(url_or_domain: str) -> bool:
    low = url_or_domain.lower()
    return any(dom in low for dom in DIRECTORY_DOMAINS)


def is_company_website(url: str, company_name: str) -> bool:
    """
    Verify that a URL's domain actually belongs to the searched company
    rather than an unrelated blog, directory, webmail host, or different firm sharing a word.
    """
    if not url or not url.startswith("http") or _is_directory_domain(url):
        return False
    host = urlparse(url).netloc.lower().split(":")[0].lstrip("www.")
    if not host or "." not in host:
        return False
    if any(host == wm or host.endswith(f".{wm}") for wm in _WEBMAIL_DOMAINS):
        return False

    host_alnum = re.sub(r"[^a-z0-9]", "", host)
    domain_root = re.sub(r"[^a-z0-9]", "", host.split(".")[0])
    if len(domain_root) < 3:
        return False

    raw_cleaned = re.sub(r"\([^)]*\)", " ", company_name)
    paren_acronyms = [
        re.sub(r"[^a-z0-9]", "", p.lower())
        for p in re.findall(r"\(([^)]+)\)", company_name)
    ]
    raw_words = [
        re.sub(r"[^a-z0-9]", "", w.lower())
        for w in re.split(r"[\s\-_/&.,]+", raw_cleaned)
    ]
    all_tokens = [
        w for w in raw_words
        if w and w not in {"m", "s", "ms", "pvt", "ltd", "limited", "private", "llp", "inc", "corp", "co", "india"}
    ]
    distinctive = [w for w in raw_words if len(w) >= 3 and w not in GENERIC_BRAND_STOPWORDS]

    if not distinctive and not all_tokens and not paren_acronyms:
        return False

    # 1. Exact joined brand or close spelling match (e.g. "renukasoftec.com" vs "Renuka Softtec")
    joined_all = "".join(all_tokens)
    joined_dist = "".join(distinctive)
    if len(joined_all) >= 5 and (joined_all == domain_root or joined_all in host_alnum):
        return True
    if len(joined_dist) >= 6 and fuzz.ratio(joined_dist, domain_root) >= 85:
        return True

    # 2. Multi-word brands (e.g. "Renuka Softec", "Acme Engineering", "Vijay Chaat House"):
    # require at least 2 distinctive tokens in domain_root OR exact match on the full domain_root.
    if len(distinctive) >= 2:
        matched_tokens = sum(
            1
            for tok in distinctive
            if any(v in domain_root for v in _BRAND_ABBREV.get(tok, (tok,)))
        )
        if matched_tokens >= 2:
            return True
        if domain_root == distinctive[0]:
            return True
    elif len(distinctive) == 1:
        # Single distinctive token (e.g. "Infosys Limited", "Yash Technologies", "Nestle India"):
        primary = distinctive[0]
        allowed_roots = {primary, f"{primary}india", f"{primary}group", f"{primary}global", f"{primary}tech"}
        for tok in all_tokens[1:]:
            for ab in _BRAND_ABBREV.get(tok, (tok,)):
                allowed_roots.add(f"{primary}{ab}")
        if domain_root in allowed_roots:
            return True

    # 3. Acronym match against domain root (e.g., "tcs" for Tata Consultancy Services)
    initials = "".join(w[0] for w in all_tokens if w)
    acronyms = [a for a in ([initials] + paren_acronyms) if len(a) >= 3]
    if any(domain_root == acr for acr in acronyms):
        return True

    return False


def extract_contact_and_post(text: str) -> tuple[str, str]:
    """Extract (contact_person, designation/post) while filtering non-person phrases."""
    for pat, is_paren in ((PERSON_WITH_LABEL_REGEX, False), (PERSON_PAREN_REGEX, True)):
        for m in pat.finditer(text):
            raw_role = m.group(2 if is_paren else 1).strip()
            raw_name = m.group(1 if is_paren else 2).strip(" .,-")
            words = [w.lower().strip(".") for w in raw_name.split()]
            if len(words) < 2 or len(words) > 4:
                continue
            if any(w in BAD_PERSON_WORDS for w in words):
                continue
            if any(ch.isdigit() for ch in raw_name):
                continue
            role_clean = re.sub(r"\s+", " ", raw_role).strip().title()
            if role_clean.lower() in {"ceo", "cfo", "coo", "md"} and not raw_role.isupper():
                continue
            role_clean = role_clean.upper() if role_clean.lower() in {"ceo", "cfo", "coo", "md"} else role_clean
            if role_clean.lower() in {"contact person", "key person"}:
                role_clean = ""
            return raw_name.title(), role_clean
    return "", ""


def extract_pan(text: str, gstin: str = "") -> str:
    """Extract verified 10-character PAN from GSTIN (chars 3-12) or explicitly labeled PAN."""
    clean_gst = gstin.strip().upper()
    if GSTIN_REGEX.fullmatch(clean_gst):
        return clean_gst[2:12]
    m = PAN_LABELED_REGEX.search(text.upper())
    if m:
        return m.group(1).upper()
    return ""


def extract_msme(text: str) -> str:
    """Extract verified Indian MSME / Udyam registration number if present."""
    m = UDYAM_REGEX.search(text.upper())
    if m:
        return m.group(1).upper()
    m2 = UAM_LABELED_REGEX.search(text.upper())
    if m2:
        return m2.group(1).upper()
    return ""


def extract_emails(text: str) -> list[str]:
    """Extract genuine business emails while excluding portal/directory/noreply addresses."""
    results: list[str] = []
    for m in EMAIL_REGEX.findall(text):
        email = m.lower().strip(".")
        local, _, domain = email.partition("@")
        if local in {"noreply", "no-reply", "donotreply", "mailer-daemon"}:
            continue
        if _is_directory_domain(domain) or domain.endswith((".png", ".jpg", ".svg", ".webp")):
            continue
        if email not in results:
            results.append(email)
    return results


def _root_url(raw_url: str) -> str:
    u = raw_url.strip().rstrip(".,;)")
    if not u.startswith("http"):
        u = f"https://{u}"
    parts = u.split("/")
    return "/".join(parts[:3]) if len(parts) >= 3 else u


def extract_website(
    text: str, candidate_urls: list[str] | None = None, company_name: str = ""
) -> str:
    """Extract official company website URL verified to belong to company_name, else return blank."""
    m = WEBSITE_LABELED_REGEX.search(text)
    if m:
        root = _root_url(m.group(1))
        if (not company_name or is_company_website(root, company_name)) and not _is_directory_domain(root):
            return root

    for u in candidate_urls or []:
        if not u.startswith("http"):
            continue
        root = _root_url(u)
        if company_name:
            if is_company_website(root, company_name):
                return root
        elif not _is_directory_domain(root):
            return root

    if company_name:
        # Check explicit http/www URLs and corporate email domains in snippets/pages
        for raw_hit in re.findall(
            r"(?:https?://|www\.)[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}(?:/[^\s<>\"')]*)?",
            text,
        ):
            root = _root_url(raw_hit)
            if is_company_website(root, company_name):
                return root
        for email in extract_emails(text):
            _, _, dom = email.partition("@")
            root = _root_url(dom)
            if is_company_website(root, company_name):
                return root
        for bare in re.findall(r"\b([a-zA-Z0-9\-]{3,}\.(?:com|in|co\.in|org|net|io|org\.in))\b", text):
            root = _root_url(bare)
            if is_company_website(root, company_name):
                return root
    return ""


ADDRESS_LABEL_PATTERN = re.compile(
    r"(?:registered\s*office\s*address|principal\s*place\s*of\s*business|office\s*address|registered\s*address|head\s*office|address)\s*(?:[:\-–]\s*|\s+(?=[A-Z0-9#]))([^\n|]{10,220})",
    flags=re.IGNORECASE,
)

BAD_ADDRESS_MARKERS = re.compile(
    r"\b(?:gst\s*number|gstin|easyleadz|knowyourgst|cleartax|mastersindia|falcon\s*ebiz|unlock\s*now|filing\s*status|gstr1|gstr3b|http://|https://)\b",
    flags=re.IGNORECASE,
)


def _is_plausible_address(addr: str) -> bool:
    if len(addr) < 10:
        return False
    if re.match(r"^(?:\+?91[\s\-]?)?\d{8,12}\b", addr.strip()):
        return False
    if GSTIN_REGEX.search(addr.upper()):
        return False
    if BAD_ADDRESS_MARKERS.search(addr):
        return False
    return True


def extract_address(text: str, location: str = "", pincode: str = "") -> str:
    """Extract a clean street/office address from labeled text/tables while rejecting SEO/GST noise."""
    # Preserve newlines when cleaning horizontal whitespace so table lines stay separated
    lines_clean = re.sub(r"[ \t\r\f\v]+", " ", text)
    lines_clean = re.sub(r"\n+", "\n", lines_clean).strip()

    # 1. Explicit Address label (handles both "Address: ..." and "Address ...")
    for m in ADDRESS_LABEL_PATTERN.finditer(lines_clean):
        addr = re.split(
            r"\b(?:Pincode|Pin\s*Code|GSTIN|GST\s*No|GST\s*Number|PAN|Phone|Mobile|Tel|Email|Website|Contact\s*Person|Entity\s*Type|Registration|Department|Nature\s*of\s*Business|Status|Filing|Show\s+Additional\s+Addresses|View\s+in\s+maps)\b",
            m.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        addr = addr.strip(" ,;.:-·")
        if _is_plausible_address(addr):
            return addr[:200]

    flat = re.sub(r"\s+", " ", lines_clean)

    # 2. Clause containing the pincode (only if free of GST/SEO noise)
    if pincode:
        for pin_match in re.finditer(
            rf"([A-Za-z0-9#/,.\-'\s]{{12,160}}\b{re.escape(pincode)}\b)",
            flat,
        ):
            addr = re.split(
                r"(?:Address\s*[:\-]?|Principal\s*Place\s*[:\-]?|GSTIN\s*[:\-]?|Phone\s*[:\-]?|·|\|)",
                pin_match.group(1),
                flags=re.IGNORECASE,
            )[-1].strip(" ,;.:-·")
            if _is_plausible_address(addr) and addr.lower() != location.lower():
                return addr[:200]

    # 3. Clause containing the city/location with street indicators
    if location:
        loc_esc = re.escape(location.split(",")[0].strip())
        street_match = re.search(
            rf"((?:Plot|Survey|Sector|Block|Phase|Road|Marg|Nagar|Colony|Park|Tower|Floor|Building|Plaza|Square|Complex|No\.?|MIDC|Industrial|Near|Opp)[^.|;\n]{{6,150}}\b{loc_esc}\b[^.|;\n]{{0,40}})",
            flat,
            flags=re.IGNORECASE,
        )
        if street_match:
            addr = street_match.group(1).strip(" ,;.:-·")
            if _is_plausible_address(addr):
                return addr[:200]

    return ""


NON_CITY_WORDS = {
    "house", "homes", "hotel", "hotels", "palace", "plaza", "foods", "food",
    "motors", "motor", "jewels", "jewel", "india", "limited", "private",
    "traders", "trader", "enterprises", "industries", "services", "solutions",
    "technologies", "technology", "company", "group", "stores", "store",
    "center", "centre", "sweets", "sweet", "pharma", "pharmaceuticals",
    "chemicals", "chemical", "bar", "cafe", "bazar", "bazaar", "market",
}


def _match_known_city(word: str) -> str:
    """Match an exact or slightly misspelled Indian city/state name (e.g. 'Ahemdabad' -> 'Ahmedabad')."""
    w = re.sub(r"[^a-z\s]", "", word.lower()).strip()
    if not w or w in NON_CITY_WORDS:
        return ""
    if w in CITY_STATE_MAP:
        return w.title()
    if len(w) >= 5 and " " not in w:
        best_city = ""
        best_score = 0.0
        for city in CITY_STATE_MAP:
            if " " in city or abs(len(city) - len(w)) > 2:
                continue
            score = fuzz.ratio(w, city)
            if score >= 86 and score > best_score:
                best_score = score
                best_city = city.title()
        if best_city:
            return best_city
    return ""


def parse_prompt_fallback(prompt: str) -> tuple[str, str]:
    """
    Deterministically extract (company_name, location) from natural prompts
    when no external LLM API key is configured.
    """
    text = prompt.strip()

    # Pattern 0: Direct GSTIN lookup ("23AAACJ5347C1Z1" or "find gst id 23AAACJ5347C1Z1")
    gstins = extract_gstins(text.upper())
    if gstins:
        rem = re.sub(
            r"\b(?:please|can|you|could|what|is|are|find|get|fetch|give|me|search|look|up|check|tell|show|need|want|details|detail|info|information|company|business|record|gstin|gst|id|no|number|for|of|about|the|in|at|from)\b",
            " ",
            re.sub(re.escape(gstins[0]), " ", text, flags=re.IGNORECASE),
            flags=re.IGNORECASE,
        )
        rem_alpha = re.sub(r"[^a-zA-Z\s]", " ", rem).strip()
        if not rem_alpha:
            return gstins[0], ""
        loc_guess = _match_known_city(rem_alpha)
        if loc_guess:
            return gstins[0], loc_guess

    # Pattern 1: Explicit key-value format ("company: X, location: Y")
    kv_match = re.search(
        r"(?:company(?:\s*name)?|name)\s*[:=]\s*([^,;\n]+?)\s*[,;\n]+\s*(?:location|city|place|address)\s*[:=]\s*([^\n,;]+)",
        text,
        flags=re.IGNORECASE,
    )
    if kv_match:
        return kv_match.group(1).strip(), kv_match.group(2).strip()

    # Pattern 2: Descriptive sentence ("Nestle India's head office ... is located at ...")
    loc_phrase = re.match(
        r"^(.+?)(?:'s|’s)?\s+(?:head\s+office|registered\s+office|branch|office|unit|factory|plant)?\s*(?:\([^)]*\))?\s*(?:is\s+)?(?:located|situated|based)\s+(?:at|in)\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if loc_phrase:
        comp = loc_phrase.group(1).strip(" ,.-'’")
        loc = loc_phrase.group(2).strip(" ,.-")
        return comp, loc

    # Strip common conversational lead-ins & trailing asks (including "what is the address of ...")
    cleaned = re.sub(
        r"^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:what(?:'s|\s+is|\s+are)|where\s+is|who\s+is|find|get|fetch|give\s+me|search|look\s*up|check|tell\s+me|show\s+me|need|want)\s+(?:the\s+)?(?:(?:gst(?:\s*number|\s*no\.?|\s*in)?|address|office\s+address|location|pincode|pin\s*code|phone(?:\s*number)?|mobile(?:\s*number)?|contact(?:\s*details|\s*number|\s*person)?|details|info|information)\s*(?:and|,)?\s*)*(?:for|of|about)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"\s+(?:gst(?:\s*number|\s*no\.?|\s*in)?|address|pincode|phone(?:\s*number)?|and\s+contact(?:\s*details)?|contact\s+details)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" ?.")

    # Pattern 3: "<Company> in/at/from <Location>"
    prep_match = re.match(
        r"^(.+?)\s+(?:in|at|from|near)\s+([A-Za-z0-9][A-Za-z0-9\s\.,\-]{1,60})$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if prep_match:
        loc_raw = prep_match.group(2).strip(" ,.-")
        fixed_city = _match_known_city(loc_raw)
        return prep_match.group(1).strip(" ,.-"), fixed_city or loc_raw

    # Pattern 4: "<Company>, <Location>" or "<Company> - <Location>"
    sep_match = re.match(r"^(.+?)\s*[,|\-–]\s*([A-Za-z0-9][A-Za-z0-9\s\.,]{1,60})$", cleaned)
    if sep_match:
        loc_raw = sep_match.group(2).strip(" ,.-")
        fixed_city = _match_known_city(loc_raw)
        return sep_match.group(1).strip(" ,.-"), fixed_city or loc_raw

    # Pattern 5: Trailing known Indian city/state without separator ("Tata motors pune", "TCS Ahemdabad")
    cleaned_lower = cleaned.lower()
    for city in sorted(CITY_STATE_MAP.keys(), key=len, reverse=True):
        city_match = re.search(rf"\s+({re.escape(city)}(?:\s+\d{{6}})?)$", cleaned_lower)
        if city_match:
            split_idx = city_match.start()
            comp_part = cleaned[:split_idx].strip(" ,.-")
            loc_part = cleaned[split_idx:].strip(" ,.-")
            if comp_part and loc_part:
                return comp_part, loc_part

    # Pattern 5b: Trailing single-word fuzzy misspelled city (e.g. "TCS Ahemdabad" -> ("TCS", "Ahmedabad"))
    words = cleaned.split()
    if len(words) >= 2:
        fuzzy_city = _match_known_city(words[-1])
        if fuzzy_city:
            return " ".join(words[:-1]).strip(" ,.-"), fuzzy_city

    return cleaned, ""


def _is_pure_location_phrase(text: str) -> bool:
    """Return True if a short phrase represents only a city/state/pincode, not a second company."""
    t = text.strip(" ,.-")
    if not t:
        return False
    if PINCODE_REGEX.fullmatch(t):
        return True
    if _match_known_city(t):
        return True
    parts = [p.strip() for p in t.split() if p.strip()]
    if len(parts) <= 3 and all(
        _match_known_city(p) or p.lower() in {"west", "east", "north", "south", "new", "navi", "greater"}
        for p in parts
    ):
        return bool(_match_known_city(" ".join(parts)) or any(_match_known_city(p) for p in parts))
    return False


def parse_multi_prompt_fallback(prompt: str) -> list[tuple[str, str]]:
    """
    Parse free-form prompts containing 1 to 100+ companies (comma/newline/semicolon/and-separated),
    either with cities ("TCS pune, TCS Ahmedabad") or company names alone ("Infosys, Wipro, TCS").
    """
    text = prompt.strip()
    if not text:
        return []

    # Strip global batch preamble like "Find GSTIN and details for:"
    text = re.sub(
        r"^(?:please\s+)?(?:can\s+you\s+)?(?:find|get|fetch|give\s+me|search|look\s*up|check|tell\s+me|show\s+me)\s+(?:the\s+)?(?:details|info|information|gst(?:\s*in|\s*number|\s*no\.?)?|address|contact(?:\s*details)?)(?:\s+and\s+\w+)*\s*(?:for|of|about)?\s*[:\-]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    # Split first by newlines and semicolons
    raw_lines = [ln.strip() for ln in re.split(r"[\r\n;]+", text) if ln.strip()]
    items: list[str] = []

    for line in raw_lines:
        # Remove leading list numbering like "1.", "1)", "-", "•"
        line = re.sub(r"^(?:\d+[\.\)]\s*|[\-•\*]\s+)", "", line).strip()
        if not line:
            continue

        comma_parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(comma_parts) == 1:
            items.append(comma_parts[0])
        elif len(comma_parts) == 2 and _is_pure_location_phrase(comma_parts[1]):
            # Single entry formatted as "<Company>, <City/State>" (never treat a lone city as a second company)
            items.append(f"{comma_parts[0]}, {comma_parts[1]}")
        else:
            # Multiple companies separated by commas ("TCS pune , TCS Ahemdabad" or "Infosys, TCS, Wipro")
            items.extend(comma_parts)

    # Split " and " / " & " only when BOTH sides clearly resolve with a city/location
    expanded: list[str] = []
    for item in items:
        item = re.sub(r"^(?:\d+[\.\)]\s*|[\-•\*]\s+)", "", item).strip()
        if not item:
            continue
        and_parts = re.split(r"\s+(?:and|&)\s+", item, flags=re.IGNORECASE)
        if len(and_parts) >= 2 and all(parse_prompt_fallback(p)[1] for p in and_parts):
            expanded.extend(and_parts)
        else:
            expanded.append(item)

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for chunk in expanded:
        comp, loc = parse_prompt_fallback(chunk)
        comp = comp.strip(" ,.-")
        loc = loc.strip(" ,.-")
        if not comp:
            continue
        key = (comp.lower(), loc.lower())
        if key not in seen:
            seen.add(key)
            pairs.append((comp, loc))
    return pairs[:150]
