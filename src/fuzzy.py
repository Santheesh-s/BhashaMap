"""Fuzzy string matching helpers (using Python's built-in difflib — zero extra packages).

Fixes common spelling errors in:
- targets (e.g., "hosptial" -> "hospital", "pharmcy" -> "pharmacy", "resturant" -> "restaurant")
- place / district / state names (e.g., "coimbator" -> "Coimbatore", "tamilnadu" -> "Tamil Nadu")
- in-results search filtering in the Streamlit app
"""

from __future__ import annotations

from difflib import SequenceMatcher, get_close_matches
from typing import Iterable, Optional

from src.schema import TARGET_OSM_TAG_MAP

# Common Indian states, major cities, and Tamil Nadu districts for fuzzy typo correction
KNOWN_PLACES_CANONICAL: tuple[str, ...] = (
    # States / UTs
    "Tamil Nadu", "Kerala", "Karnataka", "Andhra Pradesh", "Telangana",
    "Maharashtra", "Gujarat", "Rajasthan", "Madhya Pradesh", "Uttar Pradesh",
    "Bihar", "West Bengal", "Odisha", "Punjab", "Haryana", "Himachal Pradesh",
    "Uttarakhand", "Assam", "Jharkhand", "Chhattisgarh", "Goa", "Delhi",
    # Tamil Nadu districts & towns
    "Erode", "Tiruppur", "Coimbatore", "Madurai", "Chennai", "Salem",
    "Tiruchirappalli", "Trichy", "Karur", "Namakkal", "Dindigul", "Vellore",
    "Thanjavur", "Tirunelveli", "Thoothukudi", "Kanyakumari", "Hosur",
    "Krishnagiri", "Dharmapuri", "Gobichettipalayam", "Perundurai", "Bhavani",
    "Avinashi", "Kangeyam", "Dharapuram", "Udumalpet", "Pollachi", "Sathyamangalam",
    "Kanchipuram", "Cuddalore", "Villupuram", "Nagapattinam", "Sivaganga",
    "Ramanathapuram", "Virudhunagar", "Theni", "Pudukkottai", "Ariyalur",
    "Perambalur", "Nilgiris", "Ooty", "Kodaikanal",
    # Other major Indian cities
    "Bengaluru", "Bangalore", "Hyderabad", "Pune", "Mumbai", "Nagpur",
    "Jaipur", "Jodhpur", "Udaipur", "Bhopal", "Indore", "Lucknow", "Kanpur",
    "Varanasi", "Patna", "Kolkata", "Kochi", "Kozhikode", "Thiruvananthapuram",
    "Mysuru", "Mysore", "Mangalore", "Visakhapatnam", "Vijayawada", "Ahmedabad",
    "Surat", "Chandigarh", "Bhubaneswar", "Guwahati",
)


def fuzzy_similarity(a: str, b: str) -> float:
    """Return similarity ratio in [0.0, 1.0] (case-insensitive)."""
    return SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()


def fuzzy_match_one(
    text: str,
    candidates: Iterable[str],
    cutoff: float = 0.78,
) -> Optional[str]:
    """Return the closest matching candidate string if similarity >= cutoff, else None."""
    cleaned = text.strip()
    if not cleaned or len(cleaned) < 3:
        return None
    cand_list = list(candidates)
    lower_map = {c.lower(): c for c in cand_list}
    low = cleaned.lower()
    if low in lower_map:
        return lower_map[low]
    matches = get_close_matches(low, list(lower_map.keys()), n=1, cutoff=cutoff)
    if matches:
        return lower_map[matches[0]]
    return None


def fuzzy_correct_target(target: str, cutoff: float = 0.76) -> str:
    """Fix spelling typos in target names (e.g., 'hosptial' -> 'hospital')."""
    cleaned = target.strip()
    if not cleaned:
        return cleaned
    if cleaned in TARGET_OSM_TAG_MAP or cleaned.lower() in TARGET_OSM_TAG_MAP:
        return cleaned
    # Try singular form first
    low = cleaned.lower()
    if low.endswith("s") and low[:-1] in TARGET_OSM_TAG_MAP:
        return low[:-1]
    match = fuzzy_match_one(low, TARGET_OSM_TAG_MAP.keys(), cutoff=cutoff)
    return match if match else cleaned


def fuzzy_correct_place(place: str, cutoff: float = 0.80) -> str:
    """Fix spelling typos in known Indian place/district/state names.

    Leaves unknown smaller towns/villages untouched so users can still query anything.
    """
    cleaned = place.strip()
    if not cleaned:
        return cleaned
    match = fuzzy_match_one(cleaned, KNOWN_PLACES_CANONICAL, cutoff=cutoff)
    return match if match else cleaned


def fuzzy_contains(needle: str, haystack: str, cutoff: float = 0.75) -> bool:
    """True if needle appears in haystack verbatim OR fuzzily matches any word."""
    n = needle.strip().lower()
    h = haystack.strip().lower()
    if not n:
        return True
    if n in h:
        return True
    for word in h.replace(",", " ").replace("-", " ").split():
        if len(word) >= 3 and fuzzy_similarity(n, word) >= cutoff:
            return True
    return False
