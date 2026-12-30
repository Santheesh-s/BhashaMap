"""Phase 5+: Streamlit web app for BhashaMap — Multilingual Spatial Data Analysis of India.

Includes:
- Chat interface with multilingual clarification follow-up
- Interactive Folium map with Marker Clustering, Heatmap toggle, Radius Circle, and OSM attribution
- Summary metrics bar (Total, Named, Unnamed, Nearest km, Source)
- Instant in-results search filter + Hide unnamed toggle + CSV export
- Area breakdown bar chart & Google Maps links
- Side panel showing validated Pydantic JSON, timing, cache info, and fixed Overpass QL

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import folium
from folium.plugins import HeatMap, MarkerCluster
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from streamlit_folium import st_folium

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.baseline import parse_with_baseline
from src.fuzzy import fuzzy_contains
from src.overpass import OverpassClient
from src.parser import LLMParser, apply_clarification_answer
from src.schema import OperationResult, ParsedQuery, PlaceResult

load_dotenv()

st.set_page_config(
    page_title="BhashaMap — India Spatial NLQ",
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


def _looks_like_new_question(text: str) -> bool:
    """Detect if the user typed a brand-new full question while a clarification was pending."""
    low = text.lower()
    target_words = (
        "hospital", "clinic", "school", "college", "pharmacy", "atm",
        "bank", "restaurant", "hotel", "temple", "park", "petrol", "fuel", "bunk",
        "police", "bus", "station", "supermarket", "bakery", "library", "gym",
        "மருத்துவமனை", "பள்ளி", "கல்லூரி", "மருந்தகம்", "கோவில்", "வங்கி",
        "अस्पताल", "स्कूल", "कॉलेज", "फार्मेसी", "क्लिनिक", "मंदिर", "बैंक",
    )
    return len(text.split()) >= 3 and any(w in low for w in target_words)


def _filter_items(items: list[PlaceResult], search_text: str, hide_unnamed: bool) -> list[PlaceResult]:
    out = items
    if hide_unnamed:
        out = [p for p in out if p.name != "(unnamed)"]
    if search_text.strip():
        needle = search_text.strip()
        out = [
            p for p in out
            if fuzzy_contains(needle, p.name)
            or fuzzy_contains(needle, p.city_or_district)
            or fuzzy_contains(needle, p.state)
        ]
    return out


def _items_to_df(items: list[PlaceResult]) -> pd.DataFrame:
    rows = [
        {
            "Name": p.name,
            "Distance (km)": p.distance_km if p.distance_km is not None else "-",
            "City / District": p.city_or_district,
            "State": p.state,
            "Latitude": round(p.lat, 5),
            "Longitude": round(p.lon, 5),
            "Open in Maps": f"https://www.google.com/maps?q={p.lat},{p.lon}",
        }
        for p in items
    ]
    return pd.DataFrame(rows)


def render_map(
    items: list[PlaceResult],
    parsed: ParsedQuery | None,
    use_cluster: bool,
    show_heatmap: bool,
    map_style: str,
) -> None:
    """Render results on a rich Folium map with clustering, optional heatmap, and radius circle."""
    if not items:
        return

    lats = [p.lat for p in items]
    lons = [p.lon for p in items]
    center = [sum(lats) / len(lats), sum(lons) / len(lons)]

    if map_style == "OpenStreetMap":
        m = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap", attr="© OpenStreetMap contributors")
    elif map_style == "Light (CartoDB Positron)":
        m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron", attr="© OpenStreetMap contributors")
    else:
        m = folium.Map(
            location=center,
            zoom_start=12,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri — © OpenStreetMap contributors",
        )

    # Optional radius ring for nearby queries
    if parsed is not None and parsed.operation == "nearby" and parsed.distance_km:
        folium.Circle(
            location=center,
            radius=parsed.distance_km * 1000,
            color="#2563eb",
            weight=2,
            fill=True,
            fill_opacity=0.08,
            tooltip=f"~{parsed.distance_km} km search radius",
        ).add_to(m)

    # Optional density heatmap layer
    if show_heatmap:
        HeatMap([[p.lat, p.lon] for p in items], radius=18, blur=14, max_zoom=14).add_to(m)

    # Marker layer (clustered or direct)
    target_layer = MarkerCluster(name="Places").add_to(m) if use_cluster else m
    for idx, p in enumerate(items):
        is_nearest = parsed is not None and parsed.operation == "nearest" and idx == 0
        icon_color = "red" if is_nearest else ("gray" if p.name == "(unnamed)" else "blue")
        maps_url = f"https://www.google.com/maps?q={p.lat},{p.lon}"
        popup_lines = [f"<b>{p.name}</b>"]
        if is_nearest:
            popup_lines.append("<i>Nearest match</i>")
        if p.distance_km is not None:
            popup_lines.append(f"Distance: {p.distance_km:.2f} km")
        if p.city_or_district != "-":
            popup_lines.append(f"Area: {p.city_or_district}")
        popup_lines.append(f"<a href='{maps_url}' target='_blank'>Open in Google Maps</a>")
        folium.Marker(
            location=[p.lat, p.lon],
            popup=folium.Popup("<br>".join(popup_lines), max_width=260),
            tooltip=p.name,
            icon=folium.Icon(color=icon_color, icon="info-sign"),
        ).add_to(target_layer)

    if len(items) > 1:
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])

    st_folium(m, width=None, height=450, returned_objects=[])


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
        help="Use http://localhost:11434 locally, or paste your Colab tunnel URL.",
    )
    ollama_model = st.text_input(
        "Model Name",
        value=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    )

    st.divider()
    st.subheader("Map Display")
    map_style = st.selectbox("Map style", ["OpenStreetMap", "Light (CartoDB Positron)", "Satellite (Esri)"], index=0)
    use_cluster = st.checkbox("Cluster nearby pins", value=True)
    show_heatmap = st.checkbox("Show density heatmap", value=False)
    hide_unnamed = st.checkbox("Hide unnamed places", value=False)

    if st.button("Reset conversation", use_container_width=True):
        reset_conversation()
        st.rerun()

    st.divider()
    st.markdown("**Try these examples:**")
    st.markdown(
        "- `Show hospitals inside Erode district`\n"
        "- `government colleges in erode`\n"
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
st.title("🗺️ BhashaMap — Multilingual Spatial Data Analysis of India")
st.caption("Ask in English, Tamil, Tanglish, Hindi, or Hinglish • Data: © OpenStreetMap contributors")

col_main, col_panel = st.columns([1.85, 1.0], gap="large")

with col_main:
    # Show chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Handle new chat input
    prompt = st.chat_input(
        "Ask about any place in India (hospitals, banks, temples, schools, petrol bunks, ...)..."
        if st.session_state.pending_query is None
        else "Reply to the clarification question (e.g., 1 km, 5 km, or a district/state name)..."
    )

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        overpass = OverpassClient()
        parsed: ParsedQuery | None = None
        meta: dict = {}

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
                st.session_state.last_meta = {
                    "parser": ollama_model,
                    "attempts": p_res.attempts,
                    "parse_time_s": p_res.elapsed_s,
                    "error": p_res.error,
                }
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

    # Display rich spatial analysis dashboard for the latest result
    result: OperationResult | None = st.session_state.last_result
    parsed_now: ParsedQuery | None = st.session_state.last_parsed

    if result is not None and result.status == "ok" and result.items:
        search_text = st.text_input(
            "Filter results by name or area (instant, no extra API call)",
            placeholder="e.g., Perundurai, ESI, Government...",
        )
        shown_items = _filter_items(result.items, search_text, hide_unnamed)
        named_count = sum(1 for p in result.items if p.name != "(unnamed)")
        unnamed_count = len(result.items) - named_count

        # Summary KPI row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Shown", len(shown_items))
        m2.metric("Named on OSM", named_count)
        m3.metric("Unnamed on OSM", unnamed_count)
        m4.metric("Source", "Cache" if result.from_cache else "Live API")

        if shown_items:
            tab_map, tab_table, tab_insights = st.tabs(["🗺️ Map", "📋 Table & Export", "📊 Area Insights"])

            with tab_map:
                render_map(shown_items, parsed_now, use_cluster, show_heatmap, map_style)
                st.caption("Blue = named place • Red = nearest match • Gray = unnamed on OpenStreetMap")

            with tab_table:
                df = _items_to_df(shown_items)
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Open in Maps": st.column_config.LinkColumn("Open in Maps", display_text="Directions ↗"),
                    },
                )
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download results as CSV",
                    data=csv_bytes,
                    file_name=f"bhashamap_{result.target}_{result.operation}.csv",
                    mime="text/csv",
                )

            with tab_insights:
                area_counts = (
                    pd.Series([p.city_or_district for p in shown_items if p.city_or_district != "-"])
                    .value_counts()
                    .head(10)
                )
                if not area_counts.empty:
                    st.markdown("**Top Areas / Cities (by tagged `addr:city` / `addr:district`)**")
                    st.bar_chart(area_counts)
                else:
                    st.info("No `addr:city` or `addr:district` tags are set on these OpenStreetMap records.")
        else:
            st.info("No records match your current filter. Clear the search box or uncheck 'Hide unnamed places'.")

    elif result is not None and result.status == "ok" and result.operation == "count":
        st.metric(f"Count of {result.target}(s)", result.count)
    elif result is not None and result.status == "not_found":
        st.info(result.message)
    elif result is not None and result.status == "error":
        st.error(result.message)

# ---------------------------------------------------------------------------
# Right-side inspector panel (Parsed JSON + timing + Overpass QL)
# ---------------------------------------------------------------------------
with col_panel:
    st.subheader("Parsed JSON")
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
st.caption("© OpenStreetMap contributors • BhashaMap Final Year Project")
