"""Simple keyword-only baseline parser (no LLM) for Phase 6 comparison.

Supports basic English, Tamil, Tanglish, Hindi, and Hinglish keywords.
"""

from __future__ import annotations

import re
from typing import Optional

from src.fuzzy import fuzzy_correct_place, fuzzy_correct_target
from src.schema import ParsedQuery

# Keyword tables ordered carefully (most specific first)
TARGET_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("hospital", ("hospital", "hospitals", "மருத்துவமனை", "மருத்துவமனைகள்", "maruthuvamanai", "अस्पताल", "aspatal")),
    ("clinic", ("clinic", "clinics", "கிளினிக்", "क्लिनिक")),
    ("school", ("school", "schools", "பள்ளி", "பள்ளிகள்", "palli", "स्कूल", "विद्यालय")),
    ("college", ("college", "colleges", "கல்லூரி", "கல்லூரிகள்", "kalloori", "कॉलेज")),
    ("pharmacy", ("pharmacy", "pharmacies", "medical shop", "மருந்தகம்", "மருந்தகங்கள்", "marunthagam", "फार्मेसी", "दवाई")),
    ("ATM", ("atm", "atms", "ஏடிஎம்", "एटीएम")),
    ("bank", ("bank", "banks", "வங்கி", "बैंक")),
    ("restaurant", ("restaurant", "restaurants", "உணவகம்", "रेस्टोरेंट", "dhaba")),
    ("hotel", ("hotel", "hotels", "ஹோட்டல்", "होटल", "lodge")),
    ("cafe", ("cafe", "cafes", "coffee shop", "காபி")),
    ("police station", ("police station", "police", "காவல் நிலையம்", "पुलिस")),
    ("post office", ("post office", "அஞ்சல்", "डाकघर")),
    ("fuel", ("petrol bunk", "petrol pump", "petrol", "fuel", "gas station", "பெட்ரோல்", "पेट्रोल")),
    ("temple", ("temple", "temples", "கோவில்", "கோயில்", "kovil", "koyil", "मंदिर", "mandir")),
    ("church", ("church", "churches", "தேவாலயம்", "चर्च")),
    ("mosque", ("mosque", "mosques", "மசூதி", "मस्जिद", "masjid")),
    ("park", ("park", "parks", "பூங்கா", "पार्क")),
    ("library", ("library", "libraries", "நூலகம்", "पुस्तकालय")),
    ("supermarket", ("supermarket", "supermarkets", "grocery", "சூப்பர்மார்க்கெட்")),
    ("bakery", ("bakery", "bakeries", "பேக்கரி", "बेकरी")),
    ("cinema", ("cinema", "theatre", "theater", "movie", "திரையரங்கு")),
    ("gym", ("gym", "gyms", "fitness", "ஜிம்")),
    ("bus stand", ("bus stand", "bus station", "பேருந்து நிலையம்", "बस स्टैंड")),
    ("bus stop", ("bus stop", "பேருந்து நிறுத்தம்")),
    ("railway station", ("railway station", "train station", "ரயில் நிலையம்", "रेलवे स्टेशन")),
    ("airport", ("airport", "விமான நிலையம்", "हवाई अड्डा")),
    ("mall", ("mall", "malls", "மால்")),
    ("parking", ("parking", "பார்க்கிங்")),
]

COUNT_KEYWORDS = ("how many", "count", "number of", "எத்தனை", "evlo", "ethanai", "कितने", "kitne", "kitna")
NEAREST_KEYWORDS = ("nearest", "closest", "மிக அருகில்", "close", "sabse close", "sabse najdeeki", "सबसे नजदीकी", "नजदीकी")
NEARBY_KEYWORDS = ("near", "nearby", "within", "around", "அருகில்", "pakkathula", "kitta", "के पास", "ke paas", "paas")
RIVER_KEYWORDS = ("river", "ஆறு", "ஆற்றின்", "aaru", "nadi", "नदी")

KNOWN_AREAS = (
    "erode", "tiruppur", "tirupur", "coimbatore", "madurai", "chennai", "salem", "trichy",
    "tiruchirappalli", "karur", "namakkal", "dindigul", "vellore", "thanjavur",
    "tirunelveli", "thoothukudi", "kanyakumari", "hosur", "krishnagiri", "dharmapuri",
    "jaipur", "pune", "bhopal", "lucknow", "indore", "nagpur", "mysore", "mysuru",
    "bangalore", "bengaluru", "hyderabad", "delhi", "mumbai", "kolkata", "tamil nadu",
    "ஈரோடு", "திருப்பூர்", "கோயம்புத்தூர்", "மதுரை", "சேலம்", "திருச்சி", "சென்னை",
    "जयपुर", "पुणे", "भोपाल", "लखनऊ", "इंदौर", "नागपुर",
)

TAMIL_TO_EN = {
    "ஈரோடு": "Erode",
    "திருப்பூர்": "Tiruppur",
    "கோயம்புத்தூர்": "Coimbatore",
    "மதுரை": "Madurai",
    "சேலம்": "Salem",
    "திருச்சி": "Trichy",
    "சென்னை": "Chennai",
}

HINDI_TO_EN = {
    "जयपुर": "Jaipur",
    "पुणे": "Pune",
    "भोपाल": "Bhopal",
    "लखनऊ": "Lucknow",
    "इंदौर": "Indore",
    "नागपुर": "Nagpur",
}


def detect_language_style(text: str) -> str:
    """Heuristic language/script detector used for baseline & clarification phrasing."""
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "Tamil"
    if re.search(r"[\u0900-\u097F]", text):
        return "Hindi"
    lower = text.lower()
    if any(w in lower for w in ("irukura", "iruku", "kaatu", "pakkathula", "kitta", "evlo", "enga", " la ")):
        return "Tanglish"
    if any(w in lower for w in ("mein", "ke paas", "dikhao", "kitne", "hain", "kaunsa", "sabse")):
        return "Hinglish"
    return "English"


def extract_distance_km(text: str) -> Optional[float]:
    """Extract distance in km from text (supports km, கிமீ, किमी, and meters)."""
    lower = text.lower()
    m_km = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kms|kilometer|kilometers|கி\.?மீ|कि\.?मी)", lower)
    if m_km:
        return float(m_km.group(1))
    m_m = re.search(r"(\d+)\s*(?:m|meter|meters|மீட்டர்|मीटर)\b", lower)
    if m_m:
        return round(float(m_m.group(1)) / 1000.0, 3)
    return None


def _extract_target(text: str) -> str:
    lower = text.lower()
    for target, kws in TARGET_KEYWORDS:
        if any(kw in lower for kw in kws):
            return target
    # Fuzzy fallback for misspelled target words (e.g., "hosptial", "pharmcy", "schol")
    for word in re.findall(r"[a-zA-Z]{4,}", lower):
        corrected = fuzzy_correct_target(word, cutoff=0.78)
        if corrected != word:
            return corrected
    return "hospital"


def _extract_operation(text: str) -> str:
    lower = text.lower()
    if any(kw in lower for kw in COUNT_KEYWORDS):
        return "count"
    if any(kw in lower for kw in NEAREST_KEYWORDS):
        return "nearest"
    if any(kw in lower for kw in NEARBY_KEYWORDS):
        return "nearby"
    return "inside"


def _extract_area_or_place(text: str) -> tuple[str, str, Optional[str]]:
    """Return (reference_type, reference_name, district_hint)."""
    lower = text.lower()
    found_area: Optional[str] = None
    for area in KNOWN_AREAS:
        if area in lower:
            found_area = TAMIL_TO_EN.get(area) or HINDI_TO_EN.get(area) or area.title()
            break

    if any(kw in lower for kw in RIVER_KEYWORDS):
        river_name = "Kaveri" if ("kaveri" in lower or "காவிரி" in text) else ("Ganga" if ("ganga" in lower or "गंगा" in text) else "river")
        return "river", river_name, found_area

    if found_area:
        if any(w in lower for w in ("station", "bus stand", "palace", "temple", "airport", "junction")):
            return "place", found_area, found_area
        return "area", found_area, None

    # Fallback 1: any place after English/Tanglish/Hinglish prepositions (works for ANY town/village)
    m_prep = re.search(
        r"\b(?:in|inside|near|nearby|around|of|at|from)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if m_prep:
        candidate = m_prep.group(1).strip()
        candidate = re.sub(r"\b(district|city|state|town|village|area|the)\b", "", candidate, flags=re.IGNORECASE).strip()
        if candidate:
            return "area", candidate.title(), None

    # Fallback 2: Tanglish "<place> la" or Hinglish "<place> mein" / "<place> ke paas"
    m_code = re.search(
        r"([a-zA-Z]+(?:\s+[a-zA-Z]+)?)\s+(?:la|mein|ke\s+paas|kitta|pakkathula)\b",
        text,
        flags=re.IGNORECASE,
    )
    if m_code:
        candidate = m_code.group(1).strip()
        candidate = re.sub(r"\b(district|city|state|town|village|area)\b", "", candidate, flags=re.IGNORECASE).strip()
        if candidate:
            return "area", candidate.title(), None

    # Fallback 3: capitalized word
    caps = re.findall(r"\b[A-Z][a-z]+\b", text)
    if caps:
        return "place", caps[0], None
    return "area", "unknown", None


def _extract_qualifier(text: str) -> Optional[str]:
    lower = text.lower()
    if any(w in lower for w in ("government", "govt", "public", "arasu", "அரசு", "सरकारी", "sarkari")):
        return "government"
    if any(w in lower for w in ("private", "தனியார்", "प्राइवेट", "निजी")):
        return "private"
    return None


def parse_with_baseline(question: str) -> ParsedQuery:
    """Keyword-only parser baseline (fast, zero LLM calls)."""
    op = _extract_operation(question)
    target = _extract_target(question)
    dist = extract_distance_km(question)
    ref_type, ref_name, district_hint = _extract_area_or_place(question)
    qualifier = _extract_qualifier(question)

    needs_clar = False
    clar_q: Optional[str] = None
    if op == "nearby" and dist is None:
        needs_clar = True
        clar_q = "How near should I search: 1 km or 5 km?"
    elif ref_name == "unknown":
        needs_clar = True
        clar_q = "Which place, district, or state do you mean?"

    return ParsedQuery(
        operation=op,  # type: ignore[arg-type]
        target=fuzzy_correct_target(target),  # type: ignore[arg-type]
        reference_type=ref_type,  # type: ignore[arg-type]
        reference_name=fuzzy_correct_place(ref_name),
        district=fuzzy_correct_place(district_hint) if district_hint else None,
        state=None,
        distance_km=dist,
        qualifier=qualifier,
        needs_clarification=needs_clar,
        clarification_question=clar_q,
    )
