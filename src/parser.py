"""Phase 4: Multilingual LLM parser with few-shot prompt, Pydantic validation,
one automatic retry on invalid JSON, and deterministic clarification rules.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Optional

import requests
from dotenv import load_dotenv
from pydantic import ValidationError

from src.baseline import _extract_qualifier, detect_language_style, extract_distance_km
from src.fuzzy import fuzzy_correct_place, fuzzy_correct_target
from src.schema import ParsedQuery

load_dotenv()

DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

SYSTEM_PROMPT = """You convert a user's question about places in India into ONE JSON object.
Respond with JSON ONLY — no markdown fences, no extra text.

ALLOWED VALUES:
- operation:
  - "inside": user wants to SHOW/LIST/FIND targets inside a city, district, or state.
  - "nearby": user wants targets near / around / within a distance of a place or river.
  - "count": ONLY when the user asks for a number/count (how many, count, எத்தனை, evlo, कितने, kitne).
  - "nearest": user wants the closest/nearest single target (nearest, closest, மிக அருகில், सबसे नजदीकी).
- target: short singular English name of what the user is looking for (e.g., "hospital", "clinic", "school", "college", "pharmacy", "ATM", "bank", "restaurant", "hotel", "fuel", "police station", "temple", "park", "supermarket", "bus stop", "railway station", or any other place type the user asks for).
- reference_type:
  - "area": a city, town, district, or state (e.g., Erode, Coimbatore, Madurai, Jaipur, Indore, Trichy, Bhopal).
  - "place": a specific landmark, railway station, bus stand, junction, palace, temple, or airport.
  - "river": a river or waterway (e.g., Kaveri, Ganga, Yamuna, Bhavani, or unnamed "river"/"ஆறு"/"नदी").
- reference_name: short clean English name ONLY (e.g., "Erode", "Coimbatore", "Kaveri", "Madurai railway station"). Never copy filler words like "la", "mein", "pakkathula".
- district: district name in English ONLY if mentioned or clearly implied for a river/place; else null.
- state: state name in English ONLY if explicitly mentioned; NEVER guess a state. Else null.
- distance_km: positive number in kilometers if mentioned; else null.
- qualifier: "government" if user asks for government/govt/public/அரசு/सरकारी, "private" if user asks for private; else null.
- needs_clarification: true if operation is "nearby" and distance_km is null, OR if the place/river name is missing/unclear; else false.
- clarification_question: if needs_clarification is true, write a short question in the SAME language/style as the user (English, Tamil, Tanglish, Hindi, or Hinglish); else null.

EXAMPLES:
User: "Show hospitals inside Erode district"
{"operation":"inside","target":"hospital","reference_type":"area","reference_name":"Erode","district":"Erode","state":null,"distance_km":null,"needs_clarification":false,"clarification_question":null}

User: "Trichy la evlo colleges iruku?"
{"operation":"count","target":"college","reference_type":"area","reference_name":"Trichy","district":null,"state":null,"distance_km":null,"needs_clarification":false,"clarification_question":null}

User: "Erode la river pakkathula irukura hospitals kaatu"
{"operation":"nearby","target":"hospital","reference_type":"river","reference_name":"river","district":"Erode","state":null,"distance_km":null,"needs_clarification":true,"clarification_question":"River kitta evlo thoorathula venum: 1 km or 5 km?"}

User: "पुणे रेलवे स्टेशन के पास 2 किमी में फार्मेसी कहाँ है?"
{"operation":"nearby","target":"pharmacy","reference_type":"place","reference_name":"Pune railway station","district":null,"state":null,"distance_km":2,"needs_clarification":false,"clarification_question":null}

User: "Ganga river ke paas schools dikhao"
{"operation":"nearby","target":"school","reference_type":"river","reference_name":"Ganga","district":null,"state":null,"distance_km":null,"needs_clarification":true,"clarification_question":"Ganga river ke kitne paas dhoondhna hai: 1 km ya 5 km?"}"""


@dataclass
class ParseResult:
    ok: bool
    parsed: Optional[ParsedQuery]
    attempts: int
    elapsed_s: float
    raw_response: str
    error: Optional[str] = None
    model: str = DEFAULT_OLLAMA_MODEL


def _strip_code_fences(text: str) -> str:
    """Remove optional ```json ... ``` fences if a model emits them."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _missing_distance_question(lang: str) -> str:
    return {
        "Tamil": "எவ்வளவு அருகில் தேட வேண்டும்: 1 கிமீ அல்லது 5 கிமீ?",
        "Tanglish": "Evlo pakkathula thedanum: 1 km or 5 km?",
        "Hindi": "कितनी दूरी के भीतर खोजना है: 1 किमी या 5 किमी?",
        "Hinglish": "Kitni doori mein dhoondhna hai: 1 km ya 5 km?",
    }.get(lang, "How near should I search: 1 km or 5 km?")


def _missing_scope_question(lang: str, river_name: str) -> str:
    return {
        "Tamil": f"{river_name} ஆற்றின் எந்த மாவட்டம் அல்லது மாநிலத்தில் தேட வேண்டும்?",
        "Tanglish": f"{river_name} river kitta entha district or state la thedanum?",
        "Hindi": f"{river_name} नदी के किस जिले या राज्य में खोजना है?",
        "Hinglish": f"{river_name} river ke kis district ya state mein dhoondhna hai?",
    }.get(lang, f"Which district or state along the {river_name} river should I search?")


def apply_safety_rules(parsed: ParsedQuery, user_question: str) -> ParsedQuery:
    """Deterministic post-check so missing distance, qualifiers, and typos are handled reliably."""
    lang = detect_language_style(user_question)
    data = parsed.model_dump()

    # Fuzzy typo correction for targets and known Indian places/districts/states
    data["target"] = fuzzy_correct_target(data["target"])
    if data.get("reference_type") == "area" and data.get("reference_name"):
        data["reference_name"] = fuzzy_correct_place(data["reference_name"])
    if data.get("district"):
        data["district"] = fuzzy_correct_place(data["district"])
    if data.get("state"):
        data["state"] = fuzzy_correct_place(data["state"])

    if not data.get("qualifier"):
        detected_qual = _extract_qualifier(user_question)
        if detected_qual:
            data["qualifier"] = detected_qual

    if data["operation"] == "nearby" and data["distance_km"] is None:
        data["needs_clarification"] = True
        if not data.get("clarification_question"):
            data["clarification_question"] = _missing_distance_question(lang)
    elif (
        data["operation"] == "nearby"
        and data["reference_type"] == "river"
        and not (data.get("district") or data.get("state"))
    ):
        data["needs_clarification"] = True
        if not data.get("clarification_question"):
            data["clarification_question"] = _missing_scope_question(lang, data["reference_name"])

    return ParsedQuery(**data)


STATE_SPELLING_MAP = {
    "tamilnadu": "Tamil Nadu",
    "andhrapradesh": "Andhra Pradesh",
    "madhyapradesh": "Madhya Pradesh",
    "uttarpradesh": "Uttar Pradesh",
    "westbengal": "West Bengal",
    "himachalpradesh": "Himachal Pradesh",
    "arunachalpradesh": "Arunachal Pradesh",
    "jammukashmir": "Jammu and Kashmir",
}


def _normalize_place_name(text: str) -> str:
    compact = re.sub(r"\s+", "", text.strip().lower())
    if compact in STATE_SPELLING_MAP:
        return STATE_SPELLING_MAP[compact]
    return text.strip()


def apply_clarification_answer(previous: ParsedQuery, answer: str) -> ParsedQuery:
    """Merge a user's clarification reply (e.g., '1 km', 'Erode district', 'Tamil Nadu') into ParsedQuery."""
    data = previous.model_dump()
    clean = _normalize_place_name(answer)

    # 1. Check if the user gave a distance like "1 km", "5km", "500 m"
    dist = extract_distance_km(clean)
    if dist is not None and data["distance_km"] is None:
        data["distance_km"] = dist
        data["needs_clarification"] = False
        data["clarification_question"] = None
        # Still check if a river query needs a district/state
        if data["operation"] == "nearby" and data["reference_type"] == "river" and not (data.get("district") or data.get("state")):
            data["needs_clarification"] = True
            data["clarification_question"] = f"Which district or state along the {data['reference_name']} river should I search?"
        return ParsedQuery(**data)

    # 2. Otherwise treat the answer as a district/state/city clarification
    lower = clean.lower()
    place_raw = re.sub(r"\b(state|district|city|town)\b", "", clean, flags=re.IGNORECASE).strip() or clean
    place = _normalize_place_name(place_raw)

    if "state" in lower or place in STATE_SPELLING_MAP.values():
        data["state"] = place
    else:
        data["district"] = place

    # If the previous reference_name was missing, generic ("unknown"), or "India", replace it
    if data["reference_type"] == "area" and data["reference_name"].strip().lower() in ("", "unknown", "india"):
        data["reference_name"] = place

    data["needs_clarification"] = False
    data["clarification_question"] = None
    return ParsedQuery(**data)


class LLMParser:
    """Calls an Ollama-compatible server (local or Colab) with 1 retry on invalid JSON."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_seconds: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def _call_chat(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
            "messages": messages,
        }
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def parse(self, question: str, apply_rules: bool = True) -> ParseResult:
        """Parse a user question into ParsedQuery with at most 1 retry on invalid JSON."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        t0 = time.perf_counter()
        last_raw = ""
        last_err = ""

        for attempt in (1, 2):
            try:
                last_raw = self._call_chat(messages)
                cleaned = _strip_code_fences(last_raw)
                parsed = ParsedQuery.model_validate_json(cleaned)
                if apply_rules:
                    parsed = apply_safety_rules(parsed, question)
                return ParseResult(
                    ok=True,
                    parsed=parsed,
                    attempts=attempt,
                    elapsed_s=round(time.perf_counter() - t0, 2),
                    raw_response=last_raw,
                    model=self.model,
                )
            except (ValidationError, json.JSONDecodeError) as exc:
                last_err = str(exc)
                if attempt == 1:
                    # Exactly ONE retry: send the invalid output and validation error back
                    messages.append({"role": "assistant", "content": last_raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"That JSON was invalid ({last_err}). "
                                "Fix it and return ONLY a single valid JSON object matching the schema."
                            ),
                        }
                    )
            except Exception as exc:
                return ParseResult(
                    ok=False,
                    parsed=None,
                    attempts=attempt,
                    elapsed_s=round(time.perf_counter() - t0, 2),
                    raw_response=last_raw,
                    error=str(exc),
                    model=self.model,
                )

        return ParseResult(
            ok=False,
            parsed=None,
            attempts=2,
            elapsed_s=round(time.perf_counter() - t0, 2),
            raw_response=last_raw,
            error=f"Invalid JSON after 1 retry: {last_err}",
            model=self.model,
        )
