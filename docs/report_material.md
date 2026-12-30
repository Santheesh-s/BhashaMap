# BhashaMap — Report Material (Phase 7)

## 1. System Architecture Diagram

```mermaid
flowchart LR
    U["User Question\n(EN / TA / TG / HI / HG)"] --> UI["Streamlit Web App\n(app/streamlit_app.py)"]
    UI --> M{"Parser Mode"}
    M -->|Main| LLM["LLMParser\n(Ollama: qwen2.5:7b on Colab T4)"]
    M -->|Baseline| BL["Keyword Baseline\n(src/baseline.py)"]
    LLM --> VAL["Pydantic Validation\n(1 Retry on Invalid JSON)"]
    VAL --> RULES["Deterministic Safety Rules\n(Missing distance, river scope, qualifier)"]
    BL --> RULES
    RULES --> CLAR{"Needs\nClarification?"}
    CLAR -->|Yes| ASK["Ask User in\nUser's Language"]
    ASK --> U
    CLAR -->|No| TPL["Fixed Overpass QL Templates\n(Escaped, name/en/ta/hi)"]
    TPL --> CACHE{"Disk Cache\n(cache/*.json)"}
    CACHE -->|Hit| RES["OperationResult"]
    CACHE -->|Miss| OVP["Live Overpass API\n(Single lock, User-Agent, timeout)"]
    OVP --> CACHE
    OVP --> RES
    RES --> MAP["Folium Map + Table + JSON Panel\n(© OpenStreetMap contributors)"]
```

---

## 2. Real Experimental Results (Collected So Far)

### 2.1 Phase 2 Feasibility: `qwen2.5:3b` vs `qwen2.5:7b` (20 questions, zero-shot minimal prompt)

*Source files: `eval/feasibility_qwen2.5_3b.json` and `eval/feasibility_qwen2.5_7b.json`.*

| Metric | `qwen2.5:3b` | `qwen2.5:7b` | Improvement |
|---|---:|---:|---:|
| **Valid JSON** | 19/20 (95%) | 19/20 (95%) | 0% |
| **Operation Accuracy** | 10/20 (50%) | **16/20 (80%)** | **+30%** |
| **Target Accuracy** | 17/20 (85%) | **19/20 (95%)** | **+10%** |
| **Reference Type Accuracy** | 9/20 (45%) | **12/20 (60%)** | **+15%** |
| **Clarification Accuracy** | 15/20 (75%) | **16/20 (80%)** | **+5%** |
| **All 4 Core Fields Exact** | 2/20 (10%) | **8/20 (40%)** | **+30% (4×)** |
| **Typical Warm Latency (T4 GPU)** | ~1.4 s | ~2.3 s | +0.9 s |

#### Per-Language Breakdown (`qwen2.5:7b`, Phase 2)

| Language | Valid JSON | Op | Target | RefType | Clar | All 4 Exact |
|---|---:|---:|---:|---:|---:|---:|
| English | 4/4 | 4/4 | 4/4 | 2/4 | 3/4 | 1/4 |
| Tamil | 3/4 | 3/4 | 3/4 | 2/4 | 2/4 | 1/4 |
| Tanglish | 4/4 | 2/4 | 4/4 | 3/4 | 4/4 | 2/4 |
| Hindi | 4/4 | 3/4 | 4/4 | 2/4 | 4/4 | 2/4 |
| Hinglish | 4/4 | 4/4 | 4/4 | 3/4 | 3/4 | 2/4 |

---

### 2.2 Phase 6 Dev Split — Keyword Baseline (`data/eval_dev.csv`, 30 questions)

*Source file: `eval/results_dev_baseline.json`. Peak Python memory: **153.1 KB**.*

| Language | N | JSON% | Op% | Target% | RefType% | RefName% | Dist% | Exact% | After Clar% | C/M/U | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| English | 6 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 | 100.0 | 50.0 | 50.0 | 1/0/0 | 0.00 |
| Tamil | 6 | 100.0 | 100.0 | 100.0 | 100.0 | 83.3 | 100.0 | 83.3 | 83.3 | 1/0/1 | 0.00 |
| Tanglish | 6 | 100.0 | 100.0 | 100.0 | 100.0 | 83.3 | 100.0 | 83.3 | 83.3 | 1/0/0 | 0.00 |
| Hindi | 6 | 100.0 | 100.0 | 100.0 | 83.3 | 83.3 | 100.0 | 83.3 | 83.3 | 1/0/0 | 0.00 |
| Hinglish | 6 | 100.0 | 100.0 | 100.0 | 100.0 | 66.7 | 100.0 | 66.7 | 66.7 | 1/0/0 | 0.00 |

*(C/M/U = Clarification Correct / Missed / Unnecessary. Note: Keyword baseline scores high on template-style `dev` rows; fill the table below after running your unseen `test` split.)*

### 2.3 Template for Final Unseen `test` Split (Fill after running `eval/run_eval.py`)

| System | Language | N | JSON% | Op% | Target% | RefType% | RefName% | Dist% | Exact% | After Clar% | C/M/U | Avg Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | English | 60 | | | | | | | | | | |
| Baseline | Tamil | 60 | | | | | | | | | | |
| Baseline | Tanglish | 60 | | | | | | | | | | |
| Baseline | Hindi | 30 | | | | | | | | | | |
| Baseline | Hinglish | 30 | | | | | | | | | | |
| `qwen2.5:7b` (rules off) | All | 240 | | | | | | | | | | |
| `qwen2.5:7b` (rules on) | All | 240 | | | | | | | | | | |

---

## 3. Real Error Examples (from Phase 2 Outputs)

| ID | Language | Question | Observed Error | Root Cause Category | Fix Applied in Phase 4 |
|---|---|---|---|---|---|
| `ta2` | Tamil | சேலம் அருகில் 3 கிமீ தொலைவில் உள்ள மருந்தகங்கள் எவை? | `3B` predicted `target="school"` and `operation="count"` | Target + Operation | Improved few-shot prompt + `7B` model |
| `ta2` | Tamil | (same as above) | `7B` returned invalid JSON once | Output format | **1 automatic retry** with Pydantic error feedback |
| `tg4` | Tanglish | Erode la river pakkathula irukura hospitals kaatu | `3B` output `reference_name="Erode la river pakkathula"` | Place extraction | Few-shot Tanglish example in prompt |
| `hi3` | Hindi | भोपाल में कितने स्कूल हैं? | `3B` hallucinated `state="महाराष्ट्र"` (wrong state) | Hallucination | Explicit rule: never invent state |
| `en4` / `ta4` / `hg3` | EN/TA/HG | Hospitals/schools near river (no distance) | Both models returned `needs_clarification=false` | Missed clarification | Deterministic rule in `apply_safety_rules()` |
| `en3` / `hi1` / `hg1` | EN/HI/HG | Cities/districts (Coimbatore, Jaipur, Indore) | Labeled `reference_type="place"` instead of `"area"` | Schema ambiguity | Clear `area` vs `place` definitions in prompt |

---

## 4. Honest Limitations

1. **OpenStreetMap Completeness:** OSM is crowdsourced. Some small towns/villages have missing records, and many POIs lack `name` tags (shown as `(unnamed)` and sorted after named entries).
2. **Government vs Private Tagging:** Filtering by `government`/`private` relies on OSM `operator:type` and name patterns (`Govt`, `GHSS`, `ESI`, etc.), so untagged government facilities may be omitted.
3. **India-Wide Queries Blocked by Design:** Querying all of India at once would overload the public Overpass API, so the system asks for a specific state, district, or city instead.
4. **Remote GPU Tunnel Lifetimes:** Because the test laptop has a GT 710 (2 GB VRAM), Ollama runs on Google Colab's free T4 GPU. Free SSH tunnels (e.g., Pinggy) expire after ~60 minutes and generate a new URL per session.
5. **Dev vs Test Split:** The 30 drafted `dev` questions share clean structure; true generalization accuracy must be measured on the user-written unseen `test` split (240 questions) without tuning the prompt on `test`.

---

## 5. Step-by-Step Live Demo Script (3 Minutes)

1. **Start Colab Ollama Server:** Open `docs/colab_ollama.ipynb` in Colab → T4 GPU → Run All → copy `OLLAMA_BASE_URL` into `.env`.
2. **Start App:** Run `streamlit run app/streamlit_app.py`.
3. **Demo 1 — Direct English query:** `Show hospitals inside Erode district` → show Folium map, table, JSON panel, and `© OpenStreetMap contributors`.
4. **Demo 2 — Clarification flow (Tanglish):** `Erode la river pakkathula irukura hospitals kaatu` → system asks for `1 km` or `5 km` → reply `1 km` → show updated map.
5. **Demo 3 — Tamil / Hindi script:** `ஈரோடு மாவட்டத்தில் உள்ள மருத்துவமனைகளைக் காட்டு` or `जयपुर जिले में अस्पताल दिखाओ`.
6. **Demo 4 — Open Target + Qualifier:** `government colleges in erode` → show the 3 government colleges and the transparent OSM filter note.
7. **Demo 5 — Disk Cache & Safety:** Re-run Demo 1 and point to `Data source: Disk cache (...)` and `Generated Overpass QL (from fixed template)` in the right panel.
8. **Demo 6 — Baseline vs LLM:** Toggle **Keyword Baseline** in the sidebar to contrast with `qwen2.5:7b`.
