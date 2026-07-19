# Eshwar AI

**AI Copilot for Water & Pump Intelligence**

Practical troubleshooting for Indian households, farmers, and small buildings — motors, tanks, borewells, pressure, electricity, and safe water basics. Built as a lean MVP to support customers today and Eshwar hardware + SaaS tomorrow.

---

> **GitHub repo description (copy-paste)**  
> `AI copilot for Indian water & pump troubleshooting — Streamlit, Gemini, and RAG over a practical knowledge base.`
>
> **Tagline**  
> *Pump and tank intelligence for every home, farm, and rooftop.*

---

## Problem

Millions of users face recurring issues — motor heat, tank overflow, weak pressure, tripping, muddy water, drying bores, and rising pump electricity bills. Answers are scattered across dealers, WhatsApp groups, and trial-and-error. **Eshwar AI** gives structured, safety-aware guidance in simple language and creates a natural path to Eshwar products and services.

## Features (MVP)

- Streamlit chat UI with session memory
- **Google Gemini** for concise, practical replies
- **RAG** over a curated markdown knowledge base
- **ChromaDB** + local **sentence-transformers** embeddings
- Source attribution and weak-retrieval warnings
- Sample questions sidebar — no login required

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  User  →  Streamlit (app/app.py)                            │
│              │                                              │
│              ▼                                              │
│         rag_pipeline.ask()                                  │
│              │                                              │
│     ┌────────┴────────┐                                     │
│     ▼                 ▼                                     │
│  ChromaDB          Gemini API                               │
│  (top-k RAG)       (short prompt, capped tokens)            │
│     ▲                                                       │
│     │  ingest: markdown → chunks → embeddings               │
│  data/docs/*.md                                             │
└─────────────────────────────────────────────────────────────┘
```

## Tech stack

| Layer | Choice |
|--------|--------|
| UI | Streamlit |
| LLM | Google Gemini API |
| RAG | LangChain (minimal) |
| Vectors | ChromaDB |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Deploy | Streamlit Community Cloud |

## Project structure

```
eshwar_chatbot/
├── app/app.py              # Chat UI
├── backend/
│   ├── llm.py              # Gemini wrapper
│   ├── rag_pipeline.py     # Retrieve → prompt → answer
│   ├── vectorstore.py      # Chroma + embeddings
│   └── ingest.py           # Knowledge-base indexing
├── data/docs/              # Markdown knowledge base
├── data/chroma_db/         # Persisted vectors (local / rebuilt on deploy)
├── utils/                  # Config & paths
├── test_rag_local.py       # CLI smoke test
├── requirements.txt
└── .env.example
```

## Local setup

**Requirements:** Python **3.10–3.12** (3.14+ may fail on some ML wheels), Git, Gemini API key.

```powershell
# Clone
git clone https://github.com/YOUR_ORG/eshwar-chatbot.git
cd eshwar-chatbot

# Virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate         # Mac/Linux

pip install -r requirements.txt

# Environment
copy .env.example .env              # Windows
# cp .env.example .env              # Mac/Linux
# Edit .env → set GOOGLE_API_KEY
```

## Environment variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `GOOGLE_API_KEY` | Yes | — | Gemini API key |
| `GEMINI_MODEL` | No | `gemini-2.0-flash` | Model name |
| `GEMINI_MAX_OUTPUT_TOKENS` | No | `512` | Reply length cap |
| `GEMINI_TEMPERATURE` | No | `0.4` | Creativity |
| `CHROMA_PERSIST_DIR` | No | `./data/chroma_db` | Vector store path |
| `CHROMA_COLLECTION` | No | `eshwar_knowledge` | Collection name |
| `EMBEDDING_MODEL` | No | `all-MiniLM-L6-v2` | Local embeddings |
| `RAG_TOP_K` | No | `3` | Chunks retrieved |
| `RAG_SCORE_THRESHOLD` | No | `1.15` | Weak-match cutoff |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | No | `500` / `50` | Ingestion chunks |

See [.env.example](.env.example) for the full list.

## Knowledge base ingestion

Markdown guides live in `data/docs/`. Index them into Chroma:

```powershell
python -m backend.ingest --reset
```

- **`--reset`** — clears the collection before re-indexing (use after doc updates).
- Without `--reset` — appends chunks (can duplicate; prefer reset when editing docs).

**Included topics:** motor overheating, tank overflow, low pressure, motor tripping, muddy water, borewell drying, electricity overuse, water contamination basics, Eshwar auto-cut timer.

### Quick RAG test (optional)

```powershell
python test_rag_local.py
python test_rag_local.py "Why does my tank overflow daily?"
```

## Running the app

```powershell
streamlit run app/app.py
```

Open `http://localhost:8501`.

---

## Deployment (Streamlit Cloud)

### 1. Push to GitHub

```powershell
git init
git add .
git commit -m "Eshwar AI MVP — Streamlit + Gemini + RAG"
git branch -M main
git remote add origin https://github.com/YOUR_ORG/eshwar-chatbot.git
git push -u origin main
```

Do **not** commit `.env` or secrets. `data/chroma_db/` is gitignored — vectors are rebuilt on the server (see below).

### 2. Create Streamlit Cloud app

1. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
2. Connect your GitHub repo.
3. **Main file path:** `app/app.py`
4. **Branch:** `main`

### 3. Secrets / environment variables

In the app → **Settings → Secrets**, paste TOML (map to the same names as `.env`):

```toml
GOOGLE_API_KEY = "your_key_here"
GEMINI_MODEL = "gemini-2.0-flash"
GEMINI_MAX_OUTPUT_TOKENS = 512
GEMINI_TEMPERATURE = 0.4
RAG_TOP_K = 3
RAG_SCORE_THRESHOLD = 1.15
CHROMA_PERSIST_DIR = "./data/chroma_db"
```

Streamlit injects these as environment variables. `python-dotenv` in the app also loads `.env` locally only.

### 4. Chroma persistence on Cloud

| Topic | Guidance |
|--------|----------|
| **Not in Git** | `data/chroma_db/` is ignored — keeps the repo small. |
| **Ephemeral disk** | Cloud apps may lose local Chroma after cold starts or redeploys. |
| **Recommended** | Run ingestion when the vector store is empty (bootstrap on startup). |

Add this **once** near the top of `main()` in `app/app.py` (after `init_session()`):

```python
@st.cache_resource
def ensure_vector_index():
    from backend.ingest import ingest_knowledge_base
    from backend.vectorstore import get_vectorstore
    store = get_vectorstore()
    if store._collection.count() == 0:
        ingest_knowledge_base(reset=False)

# inside main():
ensure_vector_index()
```

First load builds the index (~1–3 min depending on CPU). Later loads reuse the cached resource until the app restarts.

**Alternative:** Run `python -m backend.ingest --reset` in CI and commit `data/chroma_db/` temporarily — not recommended for long-term (large binaries, stale embeddings).

### 5. Deploy

Click **Deploy**. Watch logs for:

- Successful `pip install -r requirements.txt`
- First-run embedding model download
- Ingest completion (if bootstrap is enabled)

### Common deployment issues

| Issue | Fix |
|--------|-----|
| `GOOGLE_API_KEY` missing | Add secret in Streamlit; redeploy. |
| `ModuleNotFoundError` | Confirm **Main file** is `app/app.py` and repo root has `backend/`, `utils/`. |
| App slow on first open | Normal — embeddings + ingest on cold start. Enable `@st.cache_resource` bootstrap. |
| Weak / generic answers | Chroma empty → run ingest or enable bootstrap; check logs. |
| `tokenizers` / build errors | Use Python 3.10–3.12 in Cloud runtime settings if available. |
| Out of memory | Reduce `RAG_TOP_K`, use smaller docs, or upgrade Cloud tier. |
| Secrets not picked up | Use Secrets TOML keys exactly as in `.env.example` (uppercase). |

---

## Troubleshooting (local)

| Symptom | What to try |
|---------|-------------|
| `No module named 'langchain_community'` | Activate venv; `pip install -r requirements.txt` |
| API key error | Set `GOOGLE_API_KEY` in `.env` |
| Empty or weak answers | `python -m backend.ingest --reset` |
| Import errors running UI | Run from repo root: `streamlit run app/app.py` |
| Pip fails on Python 3.14 | Install Python 3.11 or 3.12 |
| Duplicate/conflicting chunks | Re-ingest with `--reset` |

---

## Screenshots (placeholders)

Add to `docs/images/` when ready:

| File | Caption |
|------|---------|
| `docs/images/chat-home.png` | Home — title, sample questions, first reply |
| `docs/images/chat-sources.png` | Answer with knowledge-base sources |
| `docs/images/chat-weak-warning.png` | Weak retrieval warning state |
| `docs/images/sidebar.png` | Sidebar — samples + about |

```markdown
![Eshwar AI Chat](docs/images/chat-home.png)
```

---

## Future roadmap

Planned extensions (not in this MVP):

- Multilingual (Hindi, Tamil, Telugu, etc.)
- WhatsApp / SMS channel
- Voice input and photo upload (panel / tank / water colour)
- IoT telemetry from Eshwar hardware
- Predictive maintenance and usage analytics
- Subscriptions, dealer dashboards, CRM handoff

Architecture stays modular: swap channels, keep `rag_pipeline.ask()` as the core.

---

## Disclaimer

AI-generated guidance for education and triage only. **Consult a licensed technician** for electrical panels, rewiring, and drinking-water safety decisions.

---

## Eshwar Decision Assurance Platform (DAP)
The Decision Assurance Platform (DAP) is a governance layer that sits above the RAG pipeline, providing enterprise-grade observability, trust scoring, drift detection, and audit capabilities. It ensures that AI-generated responses are trustworthy, auditable, and compliant with organizational standards.

### Purpose
The DAP layer addresses critical production concerns for AI systems:

Trustworthiness: Quantifies the reliability of each AI response through multi-factor trust scoring
Observability: Captures complete decision traces for every interaction
Compliance: Enables audit trails, regulatory reporting, and governance oversight
Quality Assurance: Detects knowledge gaps, retrieval drift, and systemic issues
Security: Redacts sensitive information before persistence
### Architecture
The governance layer wraps the existing RAG pipeline without modifying its core behavior. It intercepts requests, collects structured trace data, evaluates trust, and persists artifacts to SQLite for dashboard analytics.



#### User Query
    ↓
#### DecisionAuditor (governance/auditor.py)
    ├─→ TraceCollector (captures runtime events)
    ├─→ RAG Pipeline (unchanged)
    │   ├─→ Vector Retrieval
    │   ├─→ Prompt Building
    │   └─→ Gemini LLM
    ├─→ PIIRedactor (sanitizes sensitive data)
    ├─→ TrustEngine (computes trust score)
    ├─→ SummaryGenerator (creates human-readable summary)
    ├─→ TimelineBuilder (builds replayable timeline)
    └─→ SQLiteGovernanceStore (persists artifacts)
        ├─→ sessions
        ├─→ messages
        ├─→ retrievals
        ├─→ tool_calls
        ├─→ traces
        ├─→ trust_scores
        ├─→ knowledge_gaps
        ├─→ drift_events
        └─→ feedback
### How Governance Sits Above RAG
The governance layer is non-invasive. The DecisionAuditor class in auditor.py wraps the existing rag_pipeline.ask() function. It:

Creates a session and initializes trace collection
Executes the RAG pipeline unchanged
Logs all retrievals, tool calls, and metadata
Runs governance processors (PII redaction, trust scoring, summarization)
Persists structured artifacts to SQLite
Returns the original RAG response to the UI unchanged
This design ensures the RAG pipeline remains simple and testable while adding enterprise capabilities transparently.

### Governance Console
The governance console is a Streamlit-based admin dashboard (admin.py) that provides real-time visibility into AI system performance, trust metrics, and operational health.

#### Overview
The Overview page provides a comprehensive platform health summary with key performance indicators and recent activity.

##### Platform Health Banner
Displays overall system status with color-coded indicators:

Trust Status: Based on average trust score (≥85 green, ≥70 yellow, <70 red)
Retrieval Status: Based on weak retrieval count (≥95% success green, ≥80% yellow, <80% red)
Drift Status: Based on drift alert count (≥90% clean green, ≥70% yellow, <70% red)
Knowledge Status: Based on knowledge gap count (≥85% covered green, ≥70% yellow, <70% red)
##### KPI Cards
Total Sessions: Cumulative number of user interactions
Average Trust: Mean trust score across all sessions (0-100 scale)
Average Latency: Mean response time in milliseconds
Weak Retrieval Count: Number of sessions with poor retrieval quality
Knowledge Gaps: Count of detected knowledge coverage gaps
Drift Alerts: Number of detected drift events
PII Events: Count of sessions where sensitive data was redacted
Human Reviews Pending: Sessions awaiting manual review
##### Sessions Over Time
Line chart showing daily session volume over the last 7 days. Helps identify usage patterns and traffic spikes.

##### Trust Distribution
Donut chart categorizing sessions into trust score buckets:

90-100: High trust sessions
80-89: Moderate trust sessions
70-79: Low trust sessions
<70: Critical trust sessions
##### Question Categories
Bar chart showing the distribution of question types (e.g., Motor Faults, Pressure Issues, Water Quality, Pump Scheduling). Helps understand user intent patterns.

##### Similarity Trend
Line chart showing average retrieval similarity scores over time. Declining trends may indicate knowledge base staleness or embedding drift.

##### Recent Alerts
List of the most recent governance alerts including:

Drift events with severity and description
Knowledge gap detections
Low trust session warnings
PII redaction confirmations
##### Recent Sessions
Table of the most recent sessions with session ID, user ID, and timestamp for quick access to detailed replay.

##### Trust Analyzer
The Trust Analyzer page provides detailed visibility into trust scoring mechanics and session-level trust performance.

##### Metrics Explained
Average Trust: The mean trust score across all evaluated sessions. Trust scores range from 0-100, with higher values indicating more reliable responses.

Highest Trust: The maximum trust score recorded across all sessions. Indicates the best-case system performance.

Lowest Trust: The minimum trust score recorded across all sessions. Highlights the worst-case performance requiring investigation.

Average Similarity: The mean semantic similarity score between queries and retrieved chunks (0-1 scale). Higher values indicate better retrieval relevance.

Average Sources: The mean number of unique documents retrieved per session. Indicates source diversity and evidence breadth.

Evidence Strength: A normalized score (0-1) derived from average similarity. Represents how well the retrieved evidence matches the query semantically.

Retrieval Quality: The trust engine's confidence assessment (0-1), independent of raw similarity. Reflects the system's confidence in retrieval success.

Latency: The mean response time in milliseconds. Lower values indicate better performance. Used as a factor in trust scoring.

##### Trust Trend
Line chart showing average trust scores over time (last 6 data points). Helps identify whether trust is improving, stable, or declining.

##### Trust Distribution
Bar chart showing the count of sessions in each trust score bucket (90-100, 80-89, 70-79, <70). Helps understand the overall trust profile.

##### Trust Score Breakdown
Progress bars showing the contribution of each factor to the trust score:

Evidence Strength: Similarity-based retrieval quality
Retrieval Quality: Trust engine confidence signal
Source Diversity: Ratio of unique documents to total retrievals
Latency: Performance factor (lower is better)
Overall Trust Gauge
A visual gauge displaying the current average trust score with color coding (green for ≥85, yellow for ≥70, red for <70).

##### Lowest Trust Sessions
Table listing the sessions with the lowest trust scores, including:

Session ID
Question text
Trust score
Reason for low trust
Suggested remediation actions
Drift Monitor
The Drift Monitor page detects and displays behavioral changes in the RAG system over time.

##### Drift Types Explained
Topic Drift: Detected when the most frequent user topic shifts from historical patterns. Indicates changing user interests or emerging use cases not covered by the knowledge base.

Retrieval Drift: Detected when average similarity scores drop by a configurable threshold (default 0.15). Indicates degradation in retrieval quality, possibly due to:

Knowledge base staleness
Embedding model drift
Changes in query patterns
Knowledge Drift: Detected when previously successful questions become weakly retrievable. Indicates that the knowledge base coverage has degraded for known topics.

When Each Indicates a Problem
Topic Drift: Problem when the new topic is not well-covered by existing documentation, suggesting a knowledge gap
Retrieval Drift: Problem when the drop is ≥0.15 (medium) or ≥0.30 (high), indicating systemic retrieval issues
Knowledge Drift: Problem when recent average similarity falls below the weak threshold (default 0.5), indicating critical knowledge coverage loss
Drift Events Table
Lists all detected drift events with:

Drift type
Severity (high/medium/low)
Description
Timestamp
Affected components
Knowledge Gaps
The Knowledge Gaps page identifies recurring topics where the knowledge base provides weak or no coverage.

##### Metrics Explained
Total Gaps: The number of distinct topic clusters with weak retrieval patterns.

Occurrences: The total number of questions that exhibited weak retrieval across all gaps.

Affected Sessions: The number of unique sessions impacted by knowledge gaps.

New This Week: The number of gap occurrences detected in the last 7 days.

##### Empty State Behavior
When no knowledge gaps exist, the page displays:

A professional empty state with icon and message
"No knowledge gaps detected" confirmation
Guidance that the knowledge base is well-covered
Gaps Table
Lists each knowledge gap with:

Topic: The clustered topic name (title-cased)
Occurrences: How many times this gap was detected
Affected Sessions: Number of unique sessions impacted
Priority: High (≥6 occurrences), Medium (≥3), Low (<3)
First Seen: Date when the gap was first detected
Trend: New (first seen this week), Up (increasing frequency), Steady (stable)
Recommendation: Suggested remediation action
Missing Topics Chart
Bar chart showing the top 6 missing topics by occurrence count.

##### Growth Trend
Line chart showing the cumulative growth of knowledge gap occurrences over time.

##### Recommended Documents
List of suggested markdown documents to create, with priority and reasoning.

##### Reports
The Reports page provides audit reporting and export capabilities for compliance and governance review.

##### Audit Reports
The system supports multiple report types:

Audit Report: Comprehensive session audit including:

Total sessions audited
Average trust score
Average latency
Weak retrieval count
Knowledge gap count
Drift event count
Recent session listings with trust scores
Trust Report: Detailed trust analysis including:

Sessions with trust scores
Average, highest, and lowest trust
Confidence levels
Trust score explanations
Drift Report: Drift event analysis including:

Total drift events
Event severity distribution
Event descriptions and timestamps
Knowledge Report: Knowledge base health including:

Indexed documents with retrieval counts
Average similarity per document
Knowledge gaps with recommendations
Compliance Report: Regulatory compliance summary including:

Feedback entries
Knowledge gaps
Drift events
Average trust score
Export Formats
Reports can be exported in three formats:

JSON: Full structured data with all fields
CSV: Tabular data for spreadsheet analysis
PDF: Human-readable formatted report (generated in-browser)
Report Preview
Each report type shows a text preview before export, including:

Generation timestamp
Key metrics summary
Top records (sessions, gaps, drift events, etc.)
Session Summaries
Reports include session-level summaries with:

Session ID
User ID
Timestamp
Trust score
Key metadata
Settings
The Settings page provides configuration for the governance platform.

##### General
Basic platform settings including:

Platform name and description
Timezone configuration
Session timeout settings
Models
Model configuration including:

Gemini model version
Embedding model selection
Prompt version tracking
Knowledge base version
Knowledge Base
Knowledge base management including:

Document ingestion settings
Chunk size and overlap
Similarity thresholds
Top-k retrieval configuration
Alerts
Alert configuration including:

Trust score thresholds
Weak retrieval thresholds
Drift detection sensitivity
Knowledge gap severity thresholds
Access Control
User and role management including:

User permissions
Role-based access control
Audit trail settings
System Health
System monitoring including:

Database connection status
Storage usage
Performance metrics
Error rates
Governance Metrics
The system computes the following metrics for governance and dashboard analytics.

##### Trust Score
Definition: A composite score (0-100) representing the overall trustworthiness of an AI response.

Computation: Weighted sum of five factors:

Evidence Strength (35%): Average similarity of retrieved chunks
Retrieval Quality (20%): Ratio of successful retrievals
Latency Factor (15%): Performance penalty (lower is better)
Diversity Weight (10%): Source document diversity
Source: trust_engine.py

##### Similarity
Definition: Semantic similarity score between query and retrieved chunks (0-1 scale).

Computation: Cosine similarity between query embedding and chunk embeddings from ChromaDB.

Source: Backend RAG pipeline, stored in retrievals.similarity_score

##### Retrieval Quality
Definition: Binary success indicator for retrieval operations (0 or 1).

Computation: 1.0 if retrieval is not weak, 0.0 if weak. Weak retrieval is defined by the RAG pipeline's threshold.

Source: trust_engine.py
##### Evidence Strength
Definition: Normalized average similarity of retrieved chunks (0-1).

Computation: Mean of all similarity scores for retrieved chunks, clamped to [0,1].

Source: trust_engine.py

##### Source Diversity
Definition: Ratio of unique documents to total retrieved chunks (0-1).

Computation: len(unique_documents) / len(retrieved_chunks)

Source: trust_engine.py

##### Latency
Definition: Total response time in milliseconds.

Computation: Measured from request start to response completion using perf_counter().

Source: auditor.py

##### Weak Retrieval Count
Definition: Number of sessions where retrieval quality was poor.

Computation: Count of sessions where rag_result.retrieval_weak is True.

Source: sqlite_store.py (computed from trace data)

##### Drift Count
Definition: Number of detected drift events in the system.

Computation: Count of rows in drift_events table.

Source: sqlite_store.py

##### Knowledge Gap Count
Definition: Number of detected knowledge coverage gaps.

Computation: Count of rows in knowledge_gaps table.

Source: sqlite_store.py

##### Governance Workflow
The complete governance workflow from user query to dashboard metrics:





##### Project Architecture (Governance Extension)
The governance layer extends the existing RAG architecture with enterprise capabilities:



User
↓
Streamlit User Portal (app/app.py)
↓
RAG Pipeline (backend/rag_pipeline.py)
    → ChromaDB (Vector Retrieval)
    → Gemini API (LLM Response)
↓
Governance Engine (governance/auditor.py)
    → TraceCollector (Runtime Observability)
    → PIIRedactor (Data Privacy)
    → TrustEngine (Trust Scoring)
    → SummaryGenerator (Audit Summaries)
    → TimelineBuilder (Decision Replay)
    → DriftDetector (Pattern Detection)
    → KnowledgeGapDetector (Coverage Analysis)
    → ReportGenerator (Compliance Reporting)
↓
SQLiteGovernanceStore (database/sqlite_store.py)
    → Sessions, Messages, Traces
    → Retrievals, Tool Calls
    → Trust Scores, Knowledge Gaps
    → Drift Events, Feedback
    → Reports
↓
Governance Console (frontend/admin/)
    → Overview (Platform Health)
    → Trust Analyzer (Score Analysis)
    → Drift Monitor (Pattern Detection)
    → Knowledge Gaps (Coverage Analysis)
    → Reports (Audit & Export)
    → Sessions (Conversation Audit)
    → Decision Replay (Trace Inspection)
    → Knowledge Health (Document Analytics)
Governance modules are located in governance/ and the admin dashboard in frontend/admin/.
