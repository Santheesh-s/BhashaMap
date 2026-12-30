"""Shared Pydantic schema and constants for the Multilingual Spatial NLQ project."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

OperationType = Literal["nearby", "inside", "count", "nearest"]
ReferenceType = Literal["place", "river", "area"]

# Fixed mapping from user target names to OpenStreetMap (key, value) tags.
# The LLM never writes Overpass QL tags directly.
# Core evaluation targets (the 6 studied in Phase 6) + common India POIs so users can ask anything.
TARGET_OSM_TAG_MAP: dict[str, tuple[str, str]] = {
    # Core 6 targets
    "hospital": ("amenity", "hospital"),
    "clinic": ("amenity", "clinic"),
    "school": ("amenity", "school"),
    "college": ("amenity", "college"),
    "pharmacy": ("amenity", "pharmacy"),
    "ATM": ("amenity", "atm"),
    "atm": ("amenity", "atm"),
    # Everyday places across India
    "bank": ("amenity", "bank"),
    "restaurant": ("amenity", "restaurant"),
    "cafe": ("amenity", "cafe"),
    "hotel": ("tourism", "hotel"),
    "police": ("amenity", "police"),
    "police station": ("amenity", "police"),
    "post office": ("amenity", "post_office"),
    "fuel": ("amenity", "fuel"),
    "petrol bunk": ("amenity", "fuel"),
    "petrol pump": ("amenity", "fuel"),
    "gas station": ("amenity", "fuel"),
    "temple": ("amenity", "place_of_worship"),
    "church": ("amenity", "place_of_worship"),
    "mosque": ("amenity", "place_of_worship"),
    "library": ("amenity", "library"),
    "park": ("leisure", "park"),
    "playground": ("leisure", "playground"),
    "gym": ("leisure", "fitness_centre"),
    "cinema": ("amenity", "cinema"),
    "theatre": ("amenity", "cinema"),
    "supermarket": ("shop", "supermarket"),
    "bakery": ("shop", "bakery"),
    "mall": ("shop", "mall"),
    "market": ("amenity", "marketplace"),
    "bus stop": ("highway", "bus_stop"),
    "bus stand": ("amenity", "bus_station"),
    "bus station": ("amenity", "bus_station"),
    "railway station": ("railway", "station"),
    "train station": ("railway", "station"),
    "airport": ("aeroway", "aerodrome"),
    "parking": ("amenity", "parking"),
    "fire station": ("amenity", "fire_station"),
    "university": ("amenity", "university"),
    "dentist": ("amenity", "dentist"),
    "veterinary": ("amenity", "veterinary"),
    "court": ("amenity", "courthouse"),
    "townhall": ("amenity", "townhall"),
    "water": ("amenity", "drinking_water"),
    "toilet": ("amenity", "toilets"),
    "restroom": ("amenity", "toilets"),
}

# Backwards-compatible mapping for core 6 targets
TARGET_AMENITY_MAP: dict[str, str] = {
    "hospital": "hospital",
    "clinic": "clinic",
    "school": "school",
    "college": "college",
    "pharmacy": "pharmacy",
    "ATM": "atm",
}

ALLOWED_OPERATIONS: tuple[str, ...] = ("nearby", "inside", "count", "nearest")
ALLOWED_TARGETS: tuple[str, ...] = tuple(TARGET_AMENITY_MAP.keys())
ALLOWED_REFERENCE_TYPES: tuple[str, ...] = ("place", "river", "area")


class ParsedQuery(BaseModel):
    """Structured JSON output produced by the LLM (and keyword baseline)."""

    operation: OperationType
    target: str = Field(..., min_length=1)
    reference_type: ReferenceType
    reference_name: str = Field(..., min_length=1)
    district: Optional[str] = None
    state: Optional[str] = None
    distance_km: Optional[float] = Field(default=None, gt=0, le=100)
    qualifier: Optional[str] = None  # e.g., "government", "private" (optional filter)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None


class PlaceResult(BaseModel):
    """A single OpenStreetMap place returned to the map and table."""

    name: str
    lat: float
    lon: float
    osm_type: str
    osm_id: int
    distance_km: Optional[float] = None
    city_or_district: str = "-"
    state: str = "-"


class OperationResult(BaseModel):
    """Uniform result returned by execute_operation()."""

    status: Literal["ok", "needs_clarification", "not_found", "error"]
    operation: str
    target: str
    message: str
    count: int = 0
    items: list[PlaceResult] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    from_cache: bool = False
    cached_at: Optional[str] = None
    elapsed_s: float = 0.0
    query_ql: Optional[str] = None
