# HireFlow - Intelligent Candidate Search and Evaluation

An AI-powered recruitment platform that combines semantic search with Generative AI to intelligently match candidates to job descriptions. HireFlow goes beyond traditional keyword-based filtering to understand the deeper semantic alignment between candidates and roles.

## 🚀 Features

- **Hybrid Search**: BM25 keyword scores combined with Pinecone vector similarity (0.6 / 0.4)
- **Smart Routing**: Simple queries get a fast vector search, complex ones get the full deep search
- **Multi-Query + RRF**: Deep search rewrites the query, searches each version and merges the rankings
- **AI-Powered Evaluation**: Gemini re-ranks candidates and returns a fit score with strengths, gaps and risks
- **Quality Metrics**: RAGAS scores for the search results
- **Search Memory**: Keeps the session's searches and candidate views
- **Web Interface**: Streamlit recruiter dashboard

## 🏗️ Architecture

![HireFlow architecture](docs/hireflow_architecture.png)

```
Hireflow/
├── core/                    # Core pipeline components
│   ├── ingestion.py        # Load resume and JD PDFs
│   ├── parsing.py          # LLM-based resume/JD parsing
│   ├── vector_store.py     # Pinecone index and vector search
│   ├── hybrid_indexer.py   # BM25 + vector indexing and search
│   ├── search_router.py    # Shallow/deep routing, RRF, LLM re-ranking
│   ├── re_ranker.py        # Structured AI evaluation of a candidate
│   ├── memory_rag.py       # Search memory
│   └── evaluator.py        # RAGAS quality metrics
├── utils/                   # Shared utilities
│   ├── config.py           # Settings from .env
│   ├── schemas.py          # Pydantic data models
│   ├── multi_query.py      # LLM query variations
│   └── utils.py            # Logging, PDF loading, embeddings
├── streamlit/
│   └── app.py              # Web interface
├── notebooks/               # Step-by-step logic walkthrough
├── docs/                    # Architecture diagram and animation
├── data/
│   ├── resumes/            # Resume PDFs
│   └── jds/                # Job description PDFs
├── main.py                  # CLI demo
├── BUILD_GUIDE.md           # Build the project from scratch
├── pyproject.toml           # Dependencies (uv)
└── requirements.txt         # Dependencies (pip)
```

## 🛠️ Technology Stack

- **Python 3.13+**
- **LangChain Core**: Prompts, chains (LCEL) and message types
- **Google Gemini**: LLM and embeddings
- **Pinecone**: Vector database for semantic search
- **rank-bm25**: Keyword search
- **RAGAS**: Search quality metrics
- **Streamlit**: Web interface
- **Pydantic**: Data validation and configuration
- **pypdf**: PDF text extraction

## 📋 Prerequisites

- Python 3.13 or higher
- [uv](https://docs.astral.sh/uv/) (or pip)
- Google AI API key (Gemini)
- Pinecone account and API key

## 🚀 Quick Start

1. Clone the repository and open the project folder:

   ```bash
   git clone <repository-url>
   cd <project-folder>
   ```

2. Install the dependencies, add your API keys and start the web app: see [Run the App with Streamlit](#run-the-app-with-streamlit).

To run the command-line demo instead:

```bash
uv run python main.py
```

The demo indexes the sample PDFs, runs a search and an AI evaluation, then opens a menu. It makes several Gemini calls on every run.

## 📚 Usage

### Web Interface

1. **Add Resumes**: Upload and index resume PDFs
2. **Search Candidates**: Enter the job details and get ranked candidates with an AI evaluation
3. **Memory & Evaluation**: See recent searches and run the RAGAS metrics (opened from the sidebar)

### From Python

```python
from core.ingestion import load_resumes
from core.hybrid_indexer import HybridIndexer
from core.search_router import SearchRouter
from core.vector_store import VectorStore

vector_store = VectorStore()
vector_store.initialize()

indexer = HybridIndexer(vector_store=vector_store)
indexer.index_resumes(load_resumes("data/resumes"))

router = SearchRouter(hybrid_indexer=indexer)
response = router.search("senior accountant with QuickBooks experience", top_k=5)
for candidate in response["results"]:
    print(candidate["name"], candidate["score"])
```

## 🔧 Configuration

Settings are read from `.env` by `utils/config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | required | Gemini key (`GEMINI_API_KEY` also works) |
| `PINECONE_API_KEY` | required | Pinecone key |
| `PINECONE_INDEX_NAME` | `hireflow` | Index name |
| `PINECONE_DIMENSION` | `768` | Embedding size: 768, 1536 or 3072 |
| `PINECONE_METRIC` | `cosine` | Similarity metric |
| `LLM_MODEL` | `gemini-2.5-flash` | Gemini model |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `MAX_TEXT_LENGTH` | `4000` | Maximum text length |

## 📊 Data Models

Defined in `utils/schemas.py`.

### Resume Schema
```python
class Resume(BaseModel):
    candidate_id: str
    name: str
    email: Optional[EmailStr]
    phone: Optional[str]
    location: Optional[str]
    text: str
    skills: List[str]
    experience: Optional[int]  # total years
```

### Job Description Schema
```python
class JobDescription(BaseModel):
    jd_id: str
    title: str
    text: str
    required_skills: List[str]
    optional_skills: List[str]
    min_experience: Optional[int]
    location: Optional[str]
```

### Candidate Evaluation Schema
```python
class CandidateEvaluation(BaseModel):
    candidate_id: str
    fit_score: int  # 0-100
    strengths: List[str]
    gaps: List[str]
    risks: List[str]
    summary: str
    evidence: Optional[dict]
```

## 🧪 Testing

There is no automated test suite. `uv run python main.py` exercises the full pipeline end to end, using real API calls.

## 🔍 How It Works

1. **Ingestion**: Text is extracted from each PDF
2. **Indexing**: Each resume goes into a BM25 index, and its embedding goes into Pinecone
3. **Routing**: The LLM picks shallow or deep search for the query
4. **Shallow search**: Vector similarity only
5. **Deep search**: Query variations → hybrid search for each → RRF merge → LLM re-ranking
6. **AI evaluation**: Gemini compares a candidate with the job and returns a structured evaluation
7. **Quality check**: RAGAS scores the search results on request

## 🚧 Current Status

✅ **Implemented:**
- PDF ingestion and LLM-based parsing
- Hybrid search (BM25 + Pinecone)
- Query routing, multi-query and RRF
- LLM re-ranking and candidate evaluation
- Search memory and RAGAS metrics
- Streamlit web interface and CLI demo

## Run the App with Streamlit

Run every command from the project root (the folder that contains `pyproject.toml`).

1. **Install the dependencies**

   ```bash
   uv sync
   ```

2. **Add your API keys** (skip this if you already have a `.env`, because the copy overwrites it): copy `.env.example` to `.env`, then fill in `GOOGLE_API_KEY` and `PINECONE_API_KEY`.

   ```bash
   cp .env.example .env
   ```

3. **Start the app**

   ```bash
   uv run streamlit run streamlit/app.py
   ```

4. **Open the app** at http://localhost:8501 if the browser doesn't open by itself.

5. **Search**: enter a job title, job description and required skills, then click **Find Candidates**. To add more resumes, upload PDFs under **Add Resumes** and click **Process & Index Resumes**.

Press `Ctrl+C` in the terminal to stop the app.

**Good to know**

- Don't start it with `python streamlit/app.py`. That only prints `ScriptRunContext` warnings and no page opens.
- Each time the app starts, it embeds and indexes all the PDFs in `data/resumes/`, so the first load is slow and uses some Gemini quota.
- Without uv: activate your virtual environment, run `pip install -r requirements.txt`, then `streamlit run streamlit/app.py`.
