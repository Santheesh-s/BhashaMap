"""Phase 3: Safe Overpass QL query templates, disk caching, and spatial operations.

Rules enforced by this module:
- Python builds all Overpass QL from fixed templates (the LLM never writes queries).
- All user text is escaped before entering a query.
- Place names match name, name:en, name:ta, and name:hi tags.
- Every response is cached on disk with its UTC timestamp and reused.
- Only one HTTP request runs at a time, with User-Agent, timeout, and clear error messages.
- Never queries all of India at once.
- If several places match, asks which district or state instead of guessing.
- If nothing is found, notes that OpenStreetMap data may be incomplete.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests
from dotenv import load_dotenv

from src.schema import OperationResult, ParsedQuery, PlaceResult, TARGET_AMENITY_MAP, TARGET_OSM_TAG_MAP

load_dotenv()

DEFAULT_OVERPASS_URL = os.getenv("OVERPASS_URL", "https://overpass-api.de/api/interpreter")
DEFAULT_USER_AGENT = os.getenv(
    "OVERPASS_USER_AGENT",
    "IndiaSpatialNLQStudentProject/0.1 (academic-final-year-project)",
)
DEFAULT_TIMEOUT = int(os.getenv("OVERPASS_TIMEOUT_SECONDS", "60"))
DEFAULT_CACHE_DIR = Path("cache")

# Overpass search radius limits (prevents accidentally querying all of India)
MAX_RADIUS_M = 50_000  # 50 km hard cap
DEFAULT_NEAREST_RADIUS_KM = 10.0
MAX_RESULT_ITEMS = 150

# Multilingual OSM name tags required by the project
MULTILINGUAL_NAME_TAGS = ("name", "name:en", "name:ta", "name:hi")

# Single-request lock so Overpass is never hit concurrently
_REQUEST_LOCK = threading.Lock()


def escape_overpass_string(text: str) -> str:
    """Safely escape user text before inserting it into an Overpass QL quoted string."""
    cleaned = re.sub(r"[\r\n\t]+", " ", str(text)).strip()
    # Escape backslashes first, then double quotes
    cleaned = cleaned.replace("\\", "\\\\").replace('"', '\\"')
    # Strip characters that could break out of a query block if unquoted
    return cleaned


_AREA_SUFFIX_RE = re.compile(
    r"\s+(?:district|city|town|village|state|taluk|taluka|tehsil|area|மாவட்டம்|நகரம்|जिले|जिला|राज्य)$",
    flags=re.IGNORECASE,
)


def _clean_area_name(name: str) -> str:
    """Strip common suffix words like 'district' or 'city' so OSM name tags match reliably."""
    cleaned = str(name).strip()
    cleaned = _AREA_SUFFIX_RE.sub("", cleaned).strip()
    return cleaned or str(name).strip()


_GOVT_NAME_RE = re.compile(
    r"\b(?:government|govt|ghss|ghs|g\.?h\.?|esi|municipal|corporation|panchayat|kendriya vidyalaya|navodaya)\b|அரசு|सरकारी",
    flags=re.IGNORECASE,
)


def _matches_qualifier(tags: dict[str, Any], name: str, qualifier: Optional[str]) -> bool:
    """Optional post-filter for qualifiers like 'government' or 'private' using OSM tags + name."""
    if not qualifier:
        return True
    q = qualifier.strip().lower()
    op_type = str(tags.get("operator:type", "")).strip().lower()
    operator = str(tags.get("operator", "")).strip().lower()
    if q in ("government", "govt", "public"):
        return (
            op_type in ("government", "public")
            or "government" in operator
            or "govt" in operator
            or bool(_GOVT_NAME_RE.search(name))
        )
    if q == "private":
        return op_type == "private" or "private" in operator
    return q in name.lower() or q in operator


def _multilingual_area_lines(name: str, extra_filters: str = "") -> str:
    """Build union lines matching area by name, name:en, name:ta, and name:hi."""
    safe = escape_overpass_string(_clean_area_name(name))
    lines = [
        f'  area["boundary"="administrative"]{extra_filters}["{tag}"="{safe}"];'
        for tag in MULTILINGUAL_NAME_TAGS
    ]
    return "\n".join(lines)


def _multilingual_nwr_lines(name: str, extra_filters: str = "", area_clause: str = "") -> str:
    """Build union lines matching node/way/relation by name, name:en, name:ta, and name:hi."""
    safe = escape_overpass_string(name)
    lines = [
        f'  nwr{extra_filters}["{tag}"="{safe}"]{area_clause};'
        for tag in MULTILINGUAL_NAME_TAGS
    ]
    return "\n".join(lines)


def _resolve_target_tag(target: str) -> tuple[str, str, bool]:
    """Return (osm_key, osm_value, is_regex_name_fallback) for ANY user target.

    Known targets map to exact safe OpenStreetMap tags (e.g., amenity=hospital, tourism=hotel).
    Unknown custom targets fall back safely to an escaped case-insensitive `name` search.
    """
    cleaned = str(target).strip()
    if not cleaned:
        raise ValueError("Target cannot be empty.")
    if cleaned in TARGET_OSM_TAG_MAP:
        k, v = TARGET_OSM_TAG_MAP[cleaned]
        return k, v, False
    lower = cleaned.lower()
    if lower in TARGET_OSM_TAG_MAP:
        k, v = TARGET_OSM_TAG_MAP[lower]
        return k, v, False
    # Singularize simple plural (e.g., "restaurants" -> "restaurant")
    if lower.endswith("s") and lower[:-1] in TARGET_OSM_TAG_MAP:
        k, v = TARGET_OSM_TAG_MAP[lower[:-1]]
        return k, v, False
    return "name", cleaned, True


def _target_filter_expr(target: str) -> str:
    """Build a safe Overpass QL tag filter for any target."""
    key, value, is_regex = _resolve_target_tag(target)
    if is_regex:
        safe_regex = escape_overpass_string(re.escape(value))
        return f'["{key}"~"{safe_regex}",i]'
    return f'["{key}"="{escape_overpass_string(value)}"]'


def _validate_target(target: str) -> str:
    """Backwards-compatible helper returning the OSM tag value for a target."""
    _, value, _ = _resolve_target_tag(target)
    return value


def _distance_m(distance_km: Optional[float]) -> int:
    if distance_km is None or distance_km <= 0:
        raise ValueError("distance_km must be a positive number.")
    return min(int(round(distance_km * 1000)), MAX_RADIUS_M)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two GPS points in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Fixed Overpass QL templates
# ---------------------------------------------------------------------------

def build_area_lookup_query(area_name: str, district: Optional[str] = None, state: Optional[str] = None) -> str:
    """Find matching administrative areas so we can detect ambiguity (multiple districts/states)."""
    safe_name = escape_overpass_string(area_name)
    if not safe_name:
        raise ValueError("Area name cannot be empty.")
    filters = ""
    if state:
        safe_state = escape_overpass_string(state)
        return f"""[out:json][timeout:30];
(
{_multilingual_area_lines(safe_state, '["admin_level"="4"]')}
)->.parentState;
(
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name"="{safe_name}"](area.parentState);
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name:en"="{safe_name}"](area.parentState);
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name:ta"="{safe_name}"](area.parentState);
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name:hi"="{safe_name}"](area.parentState);
);
out tags center 20;"""

    if district:
        safe_dist = escape_overpass_string(district)
        return f"""[out:json][timeout:30];
(
{_multilingual_area_lines(safe_dist, '["admin_level"~"^(5|6)$"]')}
)->.parentDist;
(
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name"="{safe_name}"](area.parentDist);
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name:en"="{safe_name}"](area.parentDist);
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name:ta"="{safe_name}"](area.parentDist);
  relation["boundary"="administrative"]["admin_level"~"^(5|6|8)$"]["name:hi"="{safe_name}"](area.parentDist);
);
out tags center 20;"""

    return f"""[out:json][timeout:30];
(
  relation["boundary"="administrative"]["admin_level"~"^(4|5|6|7|8|9|10)$"]["name"="{safe_name}"];
  relation["boundary"="administrative"]["admin_level"~"^(4|5|6|7|8|9|10)$"]["name:en"="{safe_name}"];
  relation["boundary"="administrative"]["admin_level"~"^(4|5|6|7|8|9|10)$"]["name:ta"="{safe_name}"];
  relation["boundary"="administrative"]["admin_level"~"^(4|5|6|7|8|9|10)$"]["name:hi"="{safe_name}"];
);
out tags center 20;"""


def build_inside_query(target: str, area_name: str, limit: int = MAX_RESULT_ITEMS) -> str:
    """Operation 1: Targets inside any named area (state, district, taluk, city, town, or village)."""
    tag_filter = _target_filter_expr(target)
    safe_area = escape_overpass_string(area_name)
    if not safe_area:
        raise ValueError("Area name cannot be empty.")
    return f"""[out:json][timeout:45];
(
{_multilingual_area_lines(safe_area, '["admin_level"~"^(4|5|6|7|8|9|10)$"]')}
)->.searchArea;
(
  nwr{tag_filter}(area.searchArea);
);
out center tags {int(limit)};"""


def build_nearby_place_query(
    target: str,
    place_name: str,
    distance_km: float,
    district: Optional[str] = None,
    state: Optional[str] = None,
    limit: int = MAX_RESULT_ITEMS,
) -> str:
    """Operation 2a: Targets within distance_km of a named place."""
    tag_filter = _target_filter_expr(target)
    radius_m = _distance_m(distance_km)
    safe_place = escape_overpass_string(place_name)
    if not safe_place:
        raise ValueError("Place name cannot be empty.")

    scope_block = ""
    area_clause = ""
    scope_name = district or state
    if scope_name:
        scope_block = f"""(
{_multilingual_area_lines(scope_name, '["admin_level"~"^(4|5|6|7|8|9|10)$"]')}
)->.scopeArea;
"""
        area_clause = "(area.scopeArea)"

    return f"""[out:json][timeout:45];
{scope_block}(
{_multilingual_nwr_lines(safe_place, "", area_clause)}
)->.refPlace;
(
  nwr{tag_filter}(around.refPlace:{radius_m});
);
out center tags {int(limit)};"""


def build_nearby_river_query(
    target: str,
    river_name: str,
    distance_km: float,
    district: Optional[str] = None,
    state: Optional[str] = None,
    limit: int = MAX_RESULT_ITEMS,
) -> str:
    """Operation 2b: Targets within distance_km of a named river (scoped to district/state when given)."""
    tag_filter = _target_filter_expr(target)
    radius_m = _distance_m(distance_km)
    safe_river = escape_overpass_string(river_name)
    if not safe_river:
        raise ValueError("River name cannot be empty.")

    scope_name = district or state
    if not scope_name:
        raise ValueError("River queries must be scoped to a district or state (never query all of India).")

    return f"""[out:json][timeout:45];
(
{_multilingual_area_lines(scope_name, '["admin_level"~"^(4|5|6|7|8|9|10)$"]')}
)->.scopeArea;
(
{_multilingual_nwr_lines(safe_river, '["waterway"="river"]', "(area.scopeArea)")}
)->.refRiver;
(
  nwr{tag_filter}(around.refRiver:{radius_m});
);
out center tags {int(limit)};"""


def build_count_area_query(target: str, area_name: str) -> str:
    """Operation 3a: Count targets inside any named area using Overpass `out count;`."""
    tag_filter = _target_filter_expr(target)
    safe_area = escape_overpass_string(area_name)
    if not safe_area:
        raise ValueError("Area name cannot be empty.")
    return f"""[out:json][timeout:45];
(
{_multilingual_area_lines(safe_area, '["admin_level"~"^(4|5|6|7|8|9|10)$"]')}
)->.searchArea;
(
  nwr{tag_filter}(area.searchArea);
);
out count;"""


def build_count_nearby_query(
    target: str,
    place_name: str,
    distance_km: float,
    district: Optional[str] = None,
    state: Optional[str] = None,
) -> str:
    """Operation 3b: Count targets within distance_km of a named place."""
    tag_filter = _target_filter_expr(target)
    radius_m = _distance_m(distance_km)
    safe_place = escape_overpass_string(place_name)
    if not safe_place:
        raise ValueError("Place name cannot be empty.")

    scope_block = ""
    area_clause = ""
    scope_name = district or state
    if scope_name:
        scope_block = f"""(
{_multilingual_area_lines(scope_name, '["admin_level"~"^(4|5|6|7|8|9|10)$"]')}
)->.scopeArea;
"""
        area_clause = "(area.scopeArea)"

    return f"""[out:json][timeout:45];
{scope_block}(
{_multilingual_nwr_lines(safe_place, "", area_clause)}
)->.refPlace;
(
  nwr{tag_filter}(around.refPlace:{radius_m});
);
out count;"""


def build_nearest_query(
    target: str,
    place_name: str,
    radius_km: float = DEFAULT_NEAREST_RADIUS_KM,
    district: Optional[str] = None,
    state: Optional[str] = None,
) -> str:
    """Operation 4: Fetch reference place + nearby target candidates to compute the closest in Python."""
    tag_filter = _target_filter_expr(target)
    radius_m = _distance_m(radius_km)
    safe_place = escape_overpass_string(place_name)
    if not safe_place:
        raise ValueError("Place name cannot be empty.")

    scope_block = ""
    area_clause = ""
    scope_name = district or state
    if scope_name:
        scope_block = f"""(
{_multilingual_area_lines(scope_name, '["admin_level"~"^(4|5|6|7|8|9|10)$"]')}
)->.scopeArea;
"""
        area_clause = "(area.scopeArea)"

    # Return both the reference point(s) and candidate target(s) in one request
    return f"""[out:json][timeout:45];
{scope_block}(
{_multilingual_nwr_lines(safe_place, "", area_clause)}
)->.refPlace;
(
  nwr{tag_filter}(around.refPlace:{radius_m});
)->.candidates;
.refPlace out center tags 5;
.candidates out center tags 100;"""


# ---------------------------------------------------------------------------
# Helpers to parse Overpass JSON elements
# ---------------------------------------------------------------------------

def _extract_lat_lon(el: dict[str, Any]) -> tuple[Optional[float], Optional[float]]:
    if "lat" in el and "lon" in el:
        return float(el["lat"]), float(el["lon"])
    center = el.get("center") or {}
    if "lat" in center and "lon" in center:
        return float(center["lat"]), float(center["lon"])
    return None, None


def _display_name(tags: dict[str, Any]) -> str:
    return (
        tags.get("name:en")
        or tags.get("name")
        or tags.get("name:ta")
        or tags.get("name:hi")
        or "(unnamed)"
    )


def _elements_to_places(
    elements: list[dict[str, Any]],
    ref_coords: Optional[tuple[float, float]] = None,
    qualifier: Optional[str] = None,
) -> list[PlaceResult]:
    items: list[PlaceResult] = []
    seen: set[tuple[str, float, float]] = set()
    for el in elements:
        if el.get("type") == "count":
            continue
        lat, lon = _extract_lat_lon(el)
        if lat is None or lon is None:
            continue
        tags = el.get("tags", {})
        name = _display_name(tags)
        if not _matches_qualifier(tags, name, qualifier):
            continue
        dedupe_key = (name.lower(), round(lat, 4), round(lon, 4))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        dist = None
        if ref_coords is not None:
            dist = round(haversine_km(ref_coords[0], ref_coords[1], lat, lon), 2)
        items.append(
            PlaceResult(
                name=name,
                lat=lat,
                lon=lon,
                osm_type=el.get("type", "node"),
                osm_id=int(el.get("id", 0)),
                distance_km=dist,
                city_or_district=tags.get("addr:city") or tags.get("addr:district") or "-",
                state=tags.get("addr:state") or "-",
            )
        )
    # Show named places before "(unnamed)" entries
    items.sort(key=lambda p: (p.name == "(unnamed)", p.distance_km if p.distance_km is not None else float("inf"), p.name.lower()))
    return items


# ---------------------------------------------------------------------------
# Overpass Client with disk cache and single-request locking
# ---------------------------------------------------------------------------

class OverpassClient:
    """Runs safe Overpass QL queries one at a time with disk caching and clear errors."""

    def __init__(
        self,
        endpoint: str = DEFAULT_OVERPASS_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_seconds: int = DEFAULT_TIMEOUT,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
    ) -> None:
        self.endpoint = endpoint
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.cache_dir = Path(cache_dir)

    def _cache_path(self, query: str) -> Path:
        digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"overpass_{digest}.json"

    def run_query(self, query: str) -> tuple[dict[str, Any], bool, float, str]:
        """Execute one Overpass QL query (or reuse disk cache).

        Returns: (data, from_cache, elapsed_s, cached_at_iso)
        """
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self._cache_path(query)

        if cache_file.exists():
            t0 = time.perf_counter()
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            elapsed = time.perf_counter() - t0
            return payload["data"], True, elapsed, payload.get("cached_at", "unknown")

        with _REQUEST_LOCK:
            # Check again after acquiring lock in case another caller just cached it
            if cache_file.exists():
                t0 = time.perf_counter()
                payload = json.loads(cache_file.read_text(encoding="utf-8"))
                return payload["data"], True, time.perf_counter() - t0, payload.get("cached_at", "unknown")

            headers = {"User-Agent": self.user_agent}
            t0 = time.perf_counter()
            try:
                resp = requests.post(
                    self.endpoint,
                    data={"data": query},
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            except requests.exceptions.Timeout as exc:
                raise RuntimeError(
                    f"Overpass API timed out after {self.timeout_seconds} seconds. Please try a smaller area or retry."
                ) from exc
            except requests.exceptions.RequestException as exc:
                raise RuntimeError(f"Could not reach Overpass API: {exc}") from exc

            elapsed = time.perf_counter() - t0

            if resp.status_code == 429:
                raise RuntimeError("Overpass API rate limit reached (HTTP 429). Wait a minute and try again.")
            if resp.status_code >= 500:
                raise RuntimeError(f"Overpass API server error (HTTP {resp.status_code}). Please try again shortly.")
            if resp.status_code >= 400:
                raise RuntimeError(f"Overpass API rejected the query (HTTP {resp.status_code}).")

            data = resp.json()
            cached_at = datetime.now(timezone.utc).isoformat()
            cache_file.write_text(
                json.dumps(
                    {"cached_at": cached_at, "query": query, "data": data},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return data, False, elapsed, cached_at

    def check_area_ambiguity(self, parsed: ParsedQuery) -> Optional[OperationResult]:
        """If multiple administrative areas match reference_name, ask which district or state."""
        lookup_ql = build_area_lookup_query(
            parsed.reference_name,
            district=parsed.district,
            state=parsed.state,
        )
        data, from_cache, elapsed, cached_at = self.run_query(lookup_ql)
        elements = data.get("elements", [])
        if len(elements) <= 1:
            return None

        # Deduplicate distinct admin levels / labels for a clean clarification question
        candidates: list[dict[str, Any]] = []
        seen = set()
        for el in elements:
            tags = el.get("tags", {})
            label = _display_name(tags)
            admin_level = tags.get("admin_level", "?")
            state_hint = tags.get("is_in:state") or tags.get("addr:state") or ""
            key = (label.lower(), state_hint.lower())
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                {
                    "name": label,
                    "admin_level": admin_level,
                    "state": state_hint or None,
                    "osm_id": el.get("id"),
                }
            )

        if len(candidates) <= 1:
            return None

        # Group by state if available so the user can choose clearly
        options = [
            f"{c['name']} ({c['state']})" if c["state"] else f"{c['name']} (admin level {c['admin_level']})"
            for c in candidates[:5]
        ]
        question = (
            f"I found several places named '{parsed.reference_name}': "
            + ", ".join(options)
            + ". Which district or state do you mean?"
        )
        return OperationResult(
            status="needs_clarification",
            operation=parsed.operation,
            target=parsed.target,
            message=question,
            clarification_question=question,
            candidates=candidates,
            from_cache=from_cache,
            cached_at=cached_at,
            elapsed_s=round(elapsed, 2),
            query_ql=lookup_ql,
        )

    def execute_operation(self, parsed: ParsedQuery, check_ambiguity: bool = True) -> OperationResult:
        """Execute one validated ParsedQuery using the fixed Overpass QL templates."""
        if parsed.needs_clarification:
            q = parsed.clarification_question or f"Please clarify your request for '{parsed.reference_name}'."
            return OperationResult(
                status="needs_clarification",
                operation=parsed.operation,
                target=parsed.target,
                message=q,
                clarification_question=q,
            )

        try:
            # Never query all of India at once — ask for a specific state, district, or city
            if parsed.reference_name.strip().lower() in ("india", "bharat"):
                q = "India is too large to query at once. Which state, district, or city should I search?"
                return OperationResult(
                    status="needs_clarification",
                    operation=parsed.operation,
                    target=parsed.target,
                    message=q,
                    clarification_question=q,
                )

            # Guard against missing distance for nearby
            if parsed.operation == "nearby" and parsed.distance_km is None:
                q = f"How close to '{parsed.reference_name}' should I search (for example, 1 km or 5 km)?"
                return OperationResult(
                    status="needs_clarification",
                    operation=parsed.operation,
                    target=parsed.target,
                    message=q,
                    clarification_question=q,
                )

            # River queries must be scoped to a district or state
            if parsed.operation == "nearby" and parsed.reference_type == "river" and not (parsed.district or parsed.state):
                q = f"Which district or state along the '{parsed.reference_name}' river should I search?"
                return OperationResult(
                    status="needs_clarification",
                    operation=parsed.operation,
                    target=parsed.target,
                    message=q,
                    clarification_question=q,
                )

            # Ambiguity check for area-based queries (inside / count inside area)
            if check_ambiguity and parsed.reference_type == "area" and not (parsed.district and parsed.state):
                if parsed.operation in ("inside", "count"):
                    ambig = self.check_area_ambiguity(parsed)
                    if ambig is not None:
                        return ambig

            # Choose the right fixed template
            if parsed.operation == "inside":
                ql = build_inside_query(parsed.target, parsed.reference_name)
                data, from_cache, elapsed, cached_at = self.run_query(ql)
                items = _elements_to_places(data.get("elements", []), qualifier=parsed.qualifier)
                qual_label = f"{parsed.qualifier} " if parsed.qualifier else ""
                qual_note = (
                    f" (Filtered for '{parsed.qualifier}' using OpenStreetMap tags/names; untagged places may be omitted.)"
                    if parsed.qualifier
                    else ""
                )
                if not items:
                    return OperationResult(
                        status="not_found",
                        operation=parsed.operation,
                        target=parsed.target,
                        message=(
                            f"No {qual_label}{parsed.target} records were found inside '{parsed.reference_name}'. "
                            "Note: OpenStreetMap data may be incomplete for this area." + qual_note
                        ),
                        from_cache=from_cache,
                        cached_at=cached_at,
                        elapsed_s=round(elapsed, 2),
                        query_ql=ql,
                    )
                return OperationResult(
                    status="ok",
                    operation=parsed.operation,
                    target=parsed.target,
                    message=f"Found {len(items)} {qual_label}{parsed.target}(s) inside {parsed.reference_name}.{qual_note}",
                    count=len(items),
                    items=items,
                    from_cache=from_cache,
                    cached_at=cached_at,
                    elapsed_s=round(elapsed, 2),
                    query_ql=ql,
                )

            if parsed.operation == "nearby":
                if parsed.reference_type == "river":
                    ql = build_nearby_river_query(
                        parsed.target,
                        parsed.reference_name,
                        parsed.distance_km or 1.0,
                        district=parsed.district,
                        state=parsed.state,
                    )
                else:
                    ql = build_nearby_place_query(
                        parsed.target,
                        parsed.reference_name,
                        parsed.distance_km or 1.0,
                        district=parsed.district,
                        state=parsed.state,
                    )
                data, from_cache, elapsed, cached_at = self.run_query(ql)
                items = _elements_to_places(data.get("elements", []), qualifier=parsed.qualifier)
                qual_label = f"{parsed.qualifier} " if parsed.qualifier else ""
                qual_note = (
                    f" (Filtered for '{parsed.qualifier}' using OpenStreetMap tags/names; untagged places may be omitted.)"
                    if parsed.qualifier
                    else ""
                )
                if not items:
                    return OperationResult(
                        status="not_found",
                        operation=parsed.operation,
                        target=parsed.target,
                        message=(
                            f"No {qual_label}{parsed.target} records were found within {parsed.distance_km} km of "
                            f"'{parsed.reference_name}'. Note: OpenStreetMap data may be incomplete." + qual_note
                        ),
                        from_cache=from_cache,
                        cached_at=cached_at,
                        elapsed_s=round(elapsed, 2),
                        query_ql=ql,
                    )
                return OperationResult(
                    status="ok",
                    operation=parsed.operation,
                    target=parsed.target,
                    message=(
                        f"Found {len(items)} {qual_label}{parsed.target}(s) within {parsed.distance_km} km of "
                        f"{parsed.reference_name}.{qual_note}"
                    ),
                    count=len(items),
                    items=items,
                    from_cache=from_cache,
                    cached_at=cached_at,
                    elapsed_s=round(elapsed, 2),
                    query_ql=ql,
                )

            if parsed.operation == "count":
                if parsed.reference_type == "river" and parsed.distance_km is not None:
                    ql = build_nearby_river_query(
                        parsed.target,
                        parsed.reference_name,
                        parsed.distance_km,
                        district=parsed.district,
                        state=parsed.state,
                    )
                    data, from_cache, elapsed, cached_at = self.run_query(ql)
                    items = _elements_to_places(data.get("elements", []), qualifier=parsed.qualifier)
                    total = len(items)
                    scope_text = f"within {parsed.distance_km} km of {parsed.reference_name} river"
                elif parsed.distance_km is not None:
                    ql = build_count_nearby_query(
                        parsed.target,
                        parsed.reference_name,
                        parsed.distance_km,
                        district=parsed.district,
                        state=parsed.state,
                    )
                    scope_text = f"within {parsed.distance_km} km of {parsed.reference_name}"
                    data, from_cache, elapsed, cached_at = self.run_query(ql)
                    total = 0
                    for el in data.get("elements", []):
                        if el.get("type") == "count":
                            total = int((el.get("tags") or {}).get("total", 0))
                            break
                else:
                    ql = build_count_area_query(parsed.target, parsed.reference_name)
                    scope_text = f"inside {parsed.reference_name}"
                    data, from_cache, elapsed, cached_at = self.run_query(ql)
                    total = 0
                    for el in data.get("elements", []):
                        if el.get("type") == "count":
                            total = int((el.get("tags") or {}).get("total", 0))
                            break
                if total == 0:
                    return OperationResult(
                        status="not_found",
                        operation=parsed.operation,
                        target=parsed.target,
                        message=(
                            f"0 {parsed.target} records were found {scope_text}. "
                            "Note: OpenStreetMap data may be incomplete."
                        ),
                        count=0,
                        from_cache=from_cache,
                        cached_at=cached_at,
                        elapsed_s=round(elapsed, 2),
                        query_ql=ql,
                    )
                return OperationResult(
                    status="ok",
                    operation=parsed.operation,
                    target=parsed.target,
                    message=f"There are {total} {parsed.target}(s) {scope_text}.",
                    count=total,
                    from_cache=from_cache,
                    cached_at=cached_at,
                    elapsed_s=round(elapsed, 2),
                    query_ql=ql,
                )

            if parsed.operation == "nearest":
                radius = parsed.distance_km or DEFAULT_NEAREST_RADIUS_KM
                ql = build_nearest_query(
                    parsed.target,
                    parsed.reference_name,
                    radius_km=radius,
                    district=parsed.district,
                    state=parsed.state,
                )
                data, from_cache, elapsed, cached_at = self.run_query(ql)
                elements = data.get("elements", [])
                tag_key, tag_val, is_regex = _resolve_target_tag(parsed.target)

                # Separate reference elements from candidate target elements
                ref_coords: Optional[tuple[float, float]] = None
                candidate_els: list[dict[str, Any]] = []
                for el in elements:
                    tags = el.get("tags") or {}
                    el_val = str(tags.get(tag_key, ""))
                    is_match = (tag_val.lower() in el_val.lower()) if is_regex else (el_val == tag_val)
                    if is_match:
                        candidate_els.append(el)
                    elif ref_coords is None:
                        lat, lon = _extract_lat_lon(el)
                        if lat is not None and lon is not None:
                            ref_coords = (lat, lon)

                items = _elements_to_places(candidate_els, ref_coords=ref_coords, qualifier=parsed.qualifier)
                if not items:
                    return OperationResult(
                        status="not_found",
                        operation=parsed.operation,
                        target=parsed.target,
                        message=(
                            f"No {parsed.target} was found within {radius} km of '{parsed.reference_name}'. "
                            "Note: OpenStreetMap data may be incomplete."
                        ),
                        from_cache=from_cache,
                        cached_at=cached_at,
                        elapsed_s=round(elapsed, 2),
                        query_ql=ql,
                    )

                items.sort(key=lambda p: p.distance_km if p.distance_km is not None else float("inf"))
                closest = items[0]
                dist_msg = f" (~{closest.distance_km:.2f} km away)" if closest.distance_km is not None else ""
                return OperationResult(
                    status="ok",
                    operation=parsed.operation,
                    target=parsed.target,
                    message=f"Nearest {parsed.target} to {parsed.reference_name}: {closest.name}{dist_msg}.",
                    count=len(items),
                    items=items[:5],
                    from_cache=from_cache,
                    cached_at=cached_at,
                    elapsed_s=round(elapsed, 2),
                    query_ql=ql,
                )

            raise ValueError(f"Unsupported operation: {parsed.operation}")

        except Exception as exc:
            return OperationResult(
                status="error",
                operation=parsed.operation,
                target=parsed.target,
                message=str(exc),
            )
