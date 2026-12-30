"""Unit tests for fuzzy spelling correction (src/fuzzy.py)."""

from src.baseline import parse_with_baseline
from src.fuzzy import fuzzy_contains, fuzzy_correct_place, fuzzy_correct_target


def test_fuzzy_correct_target_fixes_common_typos():
    assert fuzzy_correct_target("hosptial") == "hospital"
    assert fuzzy_correct_target("pharmcy") == "pharmacy"
    assert fuzzy_correct_target("resturant") == "restaurant"
    assert fuzzy_correct_target("colege") == "college"
    assert fuzzy_correct_target("customwordxyz") == "customwordxyz"


def test_fuzzy_correct_place_fixes_indian_city_and_state_typos():
    assert fuzzy_correct_place("coimbator") == "Coimbatore"
    assert fuzzy_correct_place("tirupur") == "Tiruppur"
    assert fuzzy_correct_place("erod") == "Erode"
    assert fuzzy_correct_place("tamilnadu") == "Tamil Nadu"
    assert fuzzy_correct_place("gobichettipalyam") == "Gobichettipalayam"
    # Unknown small village left untouched
    assert fuzzy_correct_place("Thindal") == "Thindal"


def test_fuzzy_contains_matches_typos_in_results():
    assert fuzzy_contains("perundrai", "KMCH Hospital, Perundurai") is True
    assert fuzzy_contains("goverment", "Government Arts College") is True
    assert fuzzy_contains("madurai", "Salem Junction") is False


def test_baseline_uses_fuzzy_correction():
    p = parse_with_baseline("hosptial in coimbator")
    assert p.target == "hospital"
    assert p.reference_name == "Coimbatore"
