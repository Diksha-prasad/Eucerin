# The Voice of Skin

Lightweight social-listening prototype for Eucerin hackathons. It ingests Reddit + YouTube (or offline CSVs), runs a CPU-friendly NLP stack (MiniLM embeddings, YAKE, VADER), flags rising topics, and turns clusters into Concept Cards with exportable assets.

## Features
- **Ingestion**: PRAW + YouTube Data API, with `/data/demo/*.csv` fallback for offline demos.
- **NLP**: Deduplication, sentiment/emotion tagging, MiniLM embeddings, k-means topic clustering, YAKE keywords.
- **Trend Radar**: Daily counts, WoW momentum, burst detection, 2-week Holt forecasts.
- **Idea Studio**: Concept Cards with Innovation Score (volume, momentum, negativity, brand-fit).
- **Exports**: One-click CSV/PDF downloads from the Streamlit UI.

## Setup
```powershell
# 1) Create & activate the virtual environment
python -m venv .venv
.\\.venv\\Scripts\\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Configure credentials
copy .env.example .env
# fill in Reddit + YouTube API keys (or keep blank for demo data)
```

## Running the app
```powershell
streamlit run app.py
```

The dashboard defaults to the offline CSVs. Toggle **Use Live APIs** (sidebar) once credentials are configured.

## Directory structure
```
config/guardrails.yml        # Brand guardrails + ingredient playbook
data/demo/*.csv              # Offline samples for Reddit/YouTube/TikTok
src/voice_of_skin/ingestion  # API + demo loaders
src/voice_of_skin/nlp        # Cleaning, sentiment, embeddings, clustering
src/voice_of_skin/analytics  # Trends, concept cards, exporters
src/voice_of_skin/ui         # Streamlit rendering helpers
app.py                       # Streamlit entry point
```

## Notes
- DuckDB is optional - the current prototype uses in-memory pandas flows.
- Holt forecasts are simple additive models (statsmodels). With <14 days of data the forecast gracefully skips.
- Reportlab generates the Concept Card PDF so demo teams can hand off slides/CSVs in seconds.
