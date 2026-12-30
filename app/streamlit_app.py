"""Phase 5: Streamlit web app for Multilingual Spatial Data Analysis of India.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from streamlit_folium import st_folium

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.baseline import parse_with_baseline
from src.overpass import OverpassClient
from src.parser import LLMParser, apply_clarification_answer
from src.schema import OperationResult, ParsedQuery

load_dotenv()

st.set_page_config(
    page_title="India Multilingual Spatial NLQ",
    page_icon="🗺️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None  # ParsedQuery waiting for user clarification
if "last_parsed" not in st.session_state:
    st.session_state.last_parsed = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_meta" not in st.session_state:
    st.session_state.last_meta = {}


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.pending_query = None
    st.session_state.last_parsed = None
    st.session_state.last_result = None
    st.session_state.last_meta = {}


def render_map(result: OperationResult) -> None:
    """Render results on a Folium map with © OpenStreetMap contributors attribution."""
    if not result.items:
        return

    lats = [p.lat for p in result.items]
    lons = [p.lon for p in result.items]
    center = [sum(lats) / len(lats), sum(lons) / len(lons)]

    m = folium.Map(
        location=center,
        zoom_start=12,
        tiles="OpenStreetMap",
        attr="© OpenStreetMap contributors",
    )

    for p in result.items:
        popup_lines = [f"<b>{p.name}</b>"]
        if p.distance_km is not None:
            popup_lines.append(f"Distance: {p.distance_km:.2f} km")
        if p.city_or_district != "-":
            popup_lines.append(f"Area: {p.city_or_district}")
        popup_lines.append(f"({p.lat:.5f}, {p.lon:.5f})")
        folium.Marker(
            location=[p.lat, p.lon],
            popup=folium.Popup("<br>".join(popup_lines), max_width=250),
            tooltip=p.name,
        ).add_to(m)

    if len(result.items) > 1:
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])

    st_folium(m, width=None, height=430, returned_objects=[])


def render_table(result: OperationResult) -> None:
    """Render returned places in a clean pandas table."""
    if not result.items:
        return
    rows = [
        {
            "Name": p.name,
            "Distance (km)": p.distance_km if p.distance_km is not None else "-",
            "City / District": p.city_or_district,
            "State": p.state,
            "Latitude": round(p.lat, 5),
            "Longitude": round(p.lon, 5),
        }
        for p in result.items
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Parser mode",
        ["Local / Colab LLM (Ollama)", "Keyword Baseline (no LLM)"],
        index=0,
    )
    ollama_url = st.text_input(
        "Ollama Server URL",
        value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Use http://localhost:11434 locally, or paste your Colab ngrok URL.",
    )
    ollama_model = st.text_input(
        "Model Name",
        value=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    )
    if st.button("Reset conversation", use_container_width=True):
        reset_conversation()
        st.rerun()

    st.divider()
    st.markdown("**Try these examples:**")
    st.markdown(
        "- `Show hospitals inside Erode district`\n"
        "- `ஈரோடு மாவட்டத்தில் உள்ள மருத்துவமனைகளைக் காட்டு`\n"
        "- `Erode la river pakkathula irukura hospitals kaatu`\n"
        "- `जयपुर जिले में अस्पताल दिखाओ`\n"
        "- `Indore mein kitne clinics hain?`"
    )
    st.divider()
    st.caption("Map and place data **© OpenStreetMap contributors** (via Overpass API, cached on disk).")

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("🗺️ Multilingual Spatial Data Analysis of India")
st.caption("Ask in English, Tamil, Tanglish, Hindi, or Hinglish • Data: © OpenStreetMap contributors")

col_main, col_panel = st.columns([1.8, 1.0], gap="large")

with col_main:
    # Show chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Handle new chat input
    prompt = st.chat_input(
        "Ask about any place in India (hospitals, banks, temples, restaurants, ATMs, parks, ...)..."
        if st.session_state.pending_query is None
        else "Reply to the clarification question (e.g., 1 km, 5 km, or a district name)..."
    )

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        overpass = OverpassClient()
        parsed: ParsedQuery | None = None
        meta: dict = {}

        # Detect if the user typed a brand-new full question while a clarification was pending
        def _looks_like_new_question(text: str) -> bool:
            low = text.lower()
            target_words = ("hospital", "clinic", "school", "college", "pharmacy", "atm",
                            "மருத்துவமனை", "பள்ளி", "கல்லூரி", "மருந்தகம்", "अस्पताल", "स्कूल", "कॉलेज", "फार्मेसी", "क्लिनिक")
            return len(text.split()) >= 3 and any(w in low for w in target_words)

        # Case 1: User is replying to a clarification question
        if st.session_state.pending_query is not None and not _looks_like_new_question(prompt):
            parsed = apply_clarification_answer(st.session_state.pending_query, prompt)
            st.session_state.pending_query = None
            meta = {"parser": "clarification_merge", "attempts": 1, "parse_time_s": 0.0}
        # Case 2: New question
        elif mode.startswith("Keyword"):
            st.session_state.pending_query = None
            parsed = parse_with_baseline(prompt)
            meta = {"parser": "keyword_baseline", "attempts": 1, "parse_time_s": 0.0}
        else:
            st.session_state.pending_query = None
            parser = LLMParser(base_url=ollama_url, model=ollama_model)
            with st.spinner(f"Parsing with {ollama_model}..."):
                p_res = parser.parse(prompt)
            if not p_res.ok or p_res.parsed is None:
                err_msg = f"Sorry, I could not parse that into valid JSON. Error: `{p_res.error}`"
                st.session_state.messages.append({"role": "assistant", "content": err_msg})
                st.session_state.last_parsed = None
                st.session_state.last_result = None
                st.session_state.last_meta = {"parser": ollama_model, "attempts": p_res.attempts, "parse_time_s": p_res.elapsed_s, "error": p_res.error}
                st.rerun()
            parsed = p_res.parsed
            meta = {"parser": ollama_model, "attempts": p_res.attempts, "parse_time_s": p_res.elapsed_s}

        st.session_state.last_parsed = parsed
        st.session_state.last_meta = meta

        # If parser still needs clarification, ask immediately without hitting Overpass
        if parsed.needs_clarification:
            question = parsed.clarification_question or "Could you clarify the distance or district/state?"
            st.session_state.pending_query = parsed
            st.session_state.last_result = OperationResult(
                status="needs_clarification",
                operation=parsed.operation,
                target=parsed.target,
                message=question,
                clarification_question=question,
            )
            st.session_state.messages.append({"role": "assistant", "content": question})
            st.rerun()

        # Execute the fixed Overpass QL template
        with st.spinner("Querying OpenStreetMap (Overpass API)..."):
            result = overpass.execute_operation(parsed)

        st.session_state.last_result = result
        if result.status == "needs_clarification":
            st.session_state.pending_query = parsed

        st.session_state.messages.append({"role": "assistant", "content": result.message})
        st.rerun()

    # Display map and table for the latest result
    result: OperationResult | None = st.session_state.last_result
    if result is not None and result.status == "ok" and result.items:
        st.subheader("Map")
        render_map(result)
        st.subheader(f"Results Table ({len(result.items)} shown)")
        render_table(result)
    elif result is not None and result.status == "not_found":
        st.info(result.message)
    elif result is not None and result.status == "error":
        st.error(result.message)

# ---------------------------------------------------------------------------
# Right-side inspector panel (Parsed JSON + timing + Overpass QL)
# ---------------------------------------------------------------------------
with col_panel:
    st.subheader("Parsed JSON")
    parsed_now: ParsedQuery | None = st.session_state.last_parsed
    if parsed_now is not None:
        st.json(parsed_now.model_dump())
    else:
        st.caption("Ask a question to inspect the validated JSON here.")

    meta = st.session_state.last_meta
    if meta:
        st.subheader("Run Details")
        st.write(f"- **Parser:** `{meta.get('parser', '-')}`")
        st.write(f"- **Attempts:** `{meta.get('attempts', '-')}`")
        st.write(f"- **Parse time:** `{meta.get('parse_time_s', 0):.2f} s`")

    res_now: OperationResult | None = st.session_state.last_result
    if res_now is not None and res_now.query_ql:
        cache_label = f"Disk cache ({res_now.cached_at})" if res_now.from_cache else "Live Overpass API"
        st.write(f"- **Data source:** {cache_label}")
        st.write(f"- **Overpass time:** `{res_now.elapsed_s:.2f} s`")
        with st.expander("Generated Overpass QL (from fixed template)"):
            st.code(res_now.query_ql, language="text")

st.divider()
st.caption("© OpenStreetMap contributors • Final Year Project: Multilingual Spatial NLQ for India")
