"""Unit tests for Phase 3: safe Overpass QL templates, caching, and operations."""

from unittest.mock import MagicMock, patch
import json
import pytest
import requests

from src.overpass import (
    OverpassClient,
    build_count_area_query,
    build_count_nearby_query,
    build_inside_query,
    build_nearby_place_query,
    build_nearby_river_query,
    build_nearest_query,
    escape_overpass_string,
)
from src.schema import ParsedQuery


def _mock_response(status_code: int = 200, payload: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload or {"elements": []}
    return resp


def test_escape_overpass_string_handles_quotes_backslashes_and_newlines():
    raw = 'Erode" ]; out;\n\\test'
    escaped = escape_overpass_string(raw)
    assert '\\"' in escaped
    assert "\\\\" in escaped
    assert "\n" not in escaped


def test_all_templates_use_multilingual_tags_and_fixed_amenities():
    q_inside = build_inside_query("hospital", "Erode")
    q_nearby = build_nearby_place_query("ATM", "Coimbatore Junction", 2.0)
    q_river = build_nearby_river_query("school", "Kaveri", 1.5, district="Erode")
    q_count_area = build_count_area_query("college", "Coimbatore")
    q_count_near = build_count_nearby_query("pharmacy", "Madurai", 3.0)
    q_nearest = build_nearest_query("clinic", "Salem", 5.0)

    for q in (q_inside, q_nearby, q_river, q_count_area, q_count_near, q_nearest):
        for tag in ('"name"', '"name:en"', '"name:ta"', '"name:hi"'):
            assert tag in q

    assert '["amenity"="hospital"]' in q_inside
    assert '["amenity"="atm"]' in q_nearby
    assert '["waterway"="river"]' in q_river
    assert "out count;" in q_count_area
    assert "out count;" in q_count_near
    assert "around.refPlace:5000" in q_nearest


def test_river_query_requires_district_or_state():
    with pytest.raises(ValueError, match="never query all of India"):
        build_nearby_river_query("hospital", "Ganga", 2.0)


def test_disk_cache_saves_date_and_reuses_response(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    sample = {"elements": [{"type": "node", "id": 1, "lat": 11.34, "lon": 77.71, "tags": {"name": "Test Hospital"}}]}

    with patch("src.overpass.requests.post", return_value=_mock_response(200, sample)) as mock_post:
        data1, cached1, _, ts1 = client.run_query(build_inside_query("hospital", "Erode"))
        data2, cached2, _, ts2 = client.run_query(build_inside_query("hospital", "Erode"))

    assert mock_post.call_count == 1
    assert cached1 is False
    assert cached2 is True
    assert ts1 == ts2
    assert data1 == data2

    cache_files = list(tmp_path.glob("overpass_*.json"))
    assert len(cache_files) == 1
    saved = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert "cached_at" in saved


def test_error_handling_429_500_and_timeout(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    q = build_inside_query("hospital", "Erode")

    with patch("src.overpass.requests.post", return_value=_mock_response(429)):
        with pytest.raises(RuntimeError, match="rate limit"):
            client.run_query(q)

    with patch("src.overpass.requests.post", return_value=_mock_response(503)):
        with pytest.raises(RuntimeError, match="server error"):
            client.run_query(q)

    with patch("src.overpass.requests.post", side_effect=requests.exceptions.Timeout):
        with pytest.raises(RuntimeError, match="timed out"):
            client.run_query(q)


def test_ambiguous_place_triggers_clarification_instead_of_guessing(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    ambiguous_data = {
        "elements": [
            {"type": "relation", "id": 10, "tags": {"name": "Rampur", "admin_level": "6", "is_in:state": "Uttar Pradesh"}},
            {"type": "relation", "id": 11, "tags": {"name": "Rampur", "admin_level": "6", "is_in:state": "Himachal Pradesh"}},
        ]
    }
    parsed = ParsedQuery(
        operation="inside",
        target="hospital",
        reference_type="area",
        reference_name="Rampur",
    )

    with patch("src.overpass.requests.post", return_value=_mock_response(200, ambiguous_data)):
        res = client.execute_operation(parsed)

    assert res.status == "needs_clarification"
    assert "Uttar Pradesh" in (res.clarification_question or "")
    assert "Himachal Pradesh" in (res.clarification_question or "")


def test_not_found_mentions_osm_may_be_incomplete(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    parsed = ParsedQuery(
        operation="inside",
        target="clinic",
        reference_type="area",
        reference_name="TinyVillage",
    )

    with patch("src.overpass.requests.post", return_value=_mock_response(200, {"elements": []})):
        res = client.execute_operation(parsed, check_ambiguity=False)

    assert res.status == "not_found"
    assert "OpenStreetMap" in res.message
    assert "incomplete" in res.message


def test_count_operation_reads_total(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    count_payload = {"elements": [{"type": "count", "id": 0, "tags": {"total": "42"}}]}
    parsed = ParsedQuery(
        operation="count",
        target="college",
        reference_type="area",
        reference_name="Coimbatore",
    )

    with patch("src.overpass.requests.post", return_value=_mock_response(200, count_payload)):
        res = client.execute_operation(parsed, check_ambiguity=False)

    assert res.status == "ok"
    assert res.count == 42
    assert "42" in res.message


def test_nearest_operation_sorts_by_distance(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    nearest_payload = {
        "elements": [
            {"type": "node", "id": 1, "lat": 11.3400, "lon": 77.7200, "tags": {"name": "Erode Junction"}},
            {"type": "node", "id": 2, "lat": 11.3600, "lon": 77.7400, "tags": {"name": "Far Hospital", "amenity": "hospital"}},
            {"type": "node", "id": 3, "lat": 11.3410, "lon": 77.7210, "tags": {"name": "Near Hospital", "amenity": "hospital"}},
        ]
    }
    parsed = ParsedQuery(
        operation="nearest",
        target="hospital",
        reference_type="place",
        reference_name="Erode Junction",
    )

    with patch("src.overpass.requests.post", return_value=_mock_response(200, nearest_payload)):
        res = client.execute_operation(parsed, check_ambiguity=False)

    assert res.status == "ok"
    assert res.items[0].name == "Near Hospital"
    assert res.items[0].distance_km < res.items[1].distance_km


def test_clean_area_name_strips_district_suffix():
    q = build_inside_query("hospital", "Erode district")
    assert '"name"="Erode"' in q
    assert '"name"="Erode district"' not in q


def test_qualifier_filters_government_and_deduplicates(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    payload = {
        "elements": [
            {"type": "node", "id": 1, "lat": 11.10, "lon": 77.34, "tags": {"name": "ABC Private School", "operator:type": "private"}},
            {"type": "node", "id": 2, "lat": 11.11, "lon": 77.35, "tags": {"name": "Govt High School Tiruppur"}},
            {"type": "way", "id": 3, "center": {"lat": 11.11, "lon": 77.35}, "tags": {"name": "Govt High School Tiruppur"}},
            {"type": "node", "id": 4, "lat": 11.12, "lon": 77.36, "tags": {"operator:type": "government"}},
        ]
    }
    parsed = ParsedQuery(
        operation="inside",
        target="school",
        reference_type="area",
        reference_name="Tiruppur",
        qualifier="government",
    )
    with patch("src.overpass.requests.post", return_value=_mock_response(200, payload)):
        res = client.execute_operation(parsed, check_ambiguity=False)

    assert res.status == "ok"
    # Private school excluded, duplicate way deduplicated, unnamed govt sorted after named
    assert res.count == 2
    assert res.items[0].name == "Govt High School Tiruppur"
    assert res.items[1].name == "(unnamed)"
    assert "Filtered for 'government'" in res.message


def test_india_query_asks_for_specific_area(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    parsed = ParsedQuery(operation="inside", target="temple", reference_type="area", reference_name="India")
    res = client.execute_operation(parsed)
    assert res.status == "needs_clarification"
    assert "too large" in res.message.lower()


def test_same_area_two_admin_levels_not_treated_as_ambiguous(tmp_path):
    client = OverpassClient(cache_dir=tmp_path)
    dup_admin = {
        "elements": [
            {"type": "relation", "id": 1, "tags": {"name": "Erode", "admin_level": "5"}},
            {"type": "relation", "id": 2, "tags": {"name": "Erode", "admin_level": "6"}},
        ]
    }
    parsed = ParsedQuery(operation="inside", target="college", reference_type="area", reference_name="Erode")
    with patch("src.overpass.requests.post", return_value=_mock_response(200, dup_admin)):
        assert client.check_area_ambiguity(parsed) is None
