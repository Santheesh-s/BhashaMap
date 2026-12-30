"""Unit tests for Phase 4: LLM parser (with 1 retry), safety rules, clarification merge, and baseline."""

import json
from unittest.mock import MagicMock, patch

from src.baseline import detect_language_style, parse_with_baseline
from src.parser import LLMParser, apply_clarification_answer, apply_safety_rules
from src.schema import ParsedQuery


def _mock_ollama_reply(content: str) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"message": {"content": content}}
    return resp


def test_parser_valid_json_first_attempt():
    valid = json.dumps({
        "operation": "inside",
        "target": "hospital",
        "reference_type": "area",
        "reference_name": "Erode",
        "district": "Erode",
        "state": None,
        "distance_km": None,
        "needs_clarification": False,
        "clarification_question": None,
    })
    parser = LLMParser(base_url="http://fake:11434", model="qwen2.5:7b")
    with patch("src.parser.requests.post", return_value=_mock_ollama_reply(valid)) as mock_post:
        res = parser.parse("Show hospitals inside Erode district")

    assert mock_post.call_count == 1
    assert res.ok is True
    assert res.attempts == 1
    assert res.parsed is not None
    assert res.parsed.reference_type == "area"


def test_parser_retries_once_on_invalid_json_and_succeeds():
    bad_json = '{"operation": "fly_to", "target": "hospital"}'
    fixed_json = json.dumps({
        "operation": "nearby",
        "target": "pharmacy",
        "reference_type": "place",
        "reference_name": "Salem",
        "district": None,
        "state": None,
        "distance_km": 3,
        "needs_clarification": False,
        "clarification_question": None,
    })
    parser = LLMParser(base_url="http://fake:11434", model="qwen2.5:7b")
    with patch(
        "src.parser.requests.post",
        side_effect=[_mock_ollama_reply(bad_json), _mock_ollama_reply(fixed_json)],
    ) as mock_post:
        res = parser.parse("சேலம் அருகில் 3 கிமீ தொலைவில் உள்ள மருந்தகங்கள் எவை?")

    assert mock_post.call_count == 2
    assert res.ok is True
    assert res.attempts == 2
    assert res.parsed is not None
    assert res.parsed.target == "pharmacy"


def test_parser_stops_after_one_retry_if_still_invalid():
    parser = LLMParser(base_url="http://fake:11434", model="qwen2.5:7b")
    with patch("src.parser.requests.post", return_value=_mock_ollama_reply("not json")) as mock_post:
        res = parser.parse("hello")

    assert mock_post.call_count == 2
    assert res.ok is False
    assert res.attempts == 2
    assert res.error is not None and "retry" in res.error.lower()


def test_safety_rule_forces_clarification_on_missing_distance():
    parsed = ParsedQuery(
        operation="nearby",
        target="hospital",
        reference_type="river",
        reference_name="Kaveri",
        district="Erode",
        needs_clarification=False,
    )
    updated = apply_safety_rules(parsed, "Erode la river pakkathula irukura hospitals kaatu")
    assert updated.needs_clarification is True
    assert "1 km" in (updated.clarification_question or "")
    assert "5 km" in (updated.clarification_question or "")


def test_apply_clarification_answer_merges_distance_and_district():
    q = ParsedQuery(
        operation="nearby",
        target="hospital",
        reference_type="river",
        reference_name="Kaveri",
        district="Erode",
        needs_clarification=True,
        clarification_question="How near: 1 km or 5 km?",
    )
    merged = apply_clarification_answer(q, "1 km")
    assert merged.distance_km == 1.0
    assert merged.needs_clarification is False
    assert merged.clarification_question is None

    # Clarification answer replaces generic "India" and normalizes "tamilnadu" -> "Tamil Nadu"
    q_india = ParsedQuery(
        operation="inside",
        target="temple",
        reference_type="area",
        reference_name="India",
        needs_clarification=True,
        clarification_question="Which state or district?",
    )
    merged_tn = apply_clarification_answer(q_india, "tamilnadu")
    assert merged_tn.reference_name == "Tamil Nadu"
    assert merged_tn.state == "Tamil Nadu"
    assert merged_tn.needs_clarification is False


def test_baseline_supports_five_languages():
    assert detect_language_style("ஈரோடு மாவட்டத்தில் மருத்துவமனை") == "Tamil"
    assert detect_language_style("Erode la hospitals kaatu") == "Tanglish"
    assert detect_language_style("जयपुर में अस्पताल") == "Hindi"
    assert detect_language_style("Indore mein kitne clinics hain?") == "Hinglish"
    assert detect_language_style("Show hospitals in Erode") == "English"

    p_ta = parse_with_baseline("மதுரையில் எத்தனை பள்ளிகள் உள்ளன?")
    assert p_ta.operation == "count"
    assert p_ta.target == "school"
    assert p_ta.reference_name == "Madurai"

    p_tg = parse_with_baseline("Erode la river pakkathula irukura hospitals kaatu")
    assert p_tg.operation == "nearby"
    assert p_tg.reference_type == "river"
    assert p_tg.needs_clarification is True
