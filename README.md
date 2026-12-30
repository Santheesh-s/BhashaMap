# Multilingual Natural Language Interface for Spatial Data Analysis of India

A final year project that converts questions about places in India (in **English, Tamil, Tanglish, Hindi, and Hinglish**) into structured map operations using a local Large Language Model (LLM), asks clarifying questions when needed, and displays live **OpenStreetMap** results on a map and in a table.

## Supported Operations
- **nearby**: targets within a distance of a place or river
- **inside**: targets inside a named area (city, district, state)
- **count**: number of targets inside an area or within a distance
- **nearest**: closest target to a named place

Supported targets: `hospital`, `clinic`, `school`, `college`, `pharmacy`, `ATM`.

## Folder Structure
```text
MAP_SQL/
├── app/              # Streamlit web app (Phase 5)
├── cache/            # Disk cache for Overpass API responses (Phase 3)
├── data/             # Evaluation CSV templates and datasets (Phase 6)
├── docs/             # Diagrams and report material (Phase 7)
├── eval/             # Evaluation scripts and metrics (Phase 6)
├── src/              # Core Python logic (Overpass templates, parser, baseline)
├── tests/            # Unit tests (pytest)
├── .env.example      # Sample configuration (Ollama URL & model name)
├── requirements.txt  # Python packages
└── README.md         # This guide
```

## Quick Setup (Windows PowerShell)
```powershell
# 1. Create the virtual environment (using Python 3.11)
py -3.11 -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy the example config
Copy-Item .env.example .env
```

## Switching Between Local Ollama and Google Colab
The Ollama server address is configurable via `.env`:
- **Local laptop**: `OLLAMA_BASE_URL=http://localhost:11434`
- **Google Colab**: run Ollama on Colab, expose it with a tunnel URL, and set `OLLAMA_BASE_URL=https://<your-tunnel-url>`

## Attribution
Map and place data © OpenStreetMap contributors, queried live via the Overpass API (with disk caching and rate-limit handling).

## Project Phases
1. **Setup** — folders, virtual environment, `requirements.txt`, `README.md`
2. **Feasibility** — fetch hospitals in Erode district + test candidate LLMs on 20 questions
3. **Operations** — four safe Overpass QL templates with caching and unit tests
4. **Parser** — prompt, Pydantic validation, single retry, and keyword-only baseline
5. **App** — Streamlit chat, clarification follow-up, Folium map, table, and JSON panel
6. **Evaluation** — dev/test CSV template, 30 dev questions, metrics across 5 languages
7. **Report material** — architecture diagram, result tables, error examples, demo steps
