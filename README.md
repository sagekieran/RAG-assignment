# Company-Specific RAG Pipeline

A RAG pipeline using **Metadata-Filtered RAG** with auto-detection of query intent.

## Tech Stack

- **Vector DB**: MongoDB Atlas (local via Docker)
- **Embeddings/LLM**: OpenAI (text-embedding-3-small, gpt-4o-mini)
- **Framework**: LangChain

## Setup

```bash
# 1. Start MongoDB
docker-compose up -d

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create `.env`:
```env
OPENAI_API_KEY=your_key
MONGO_DB_URL=mongodb://localhost:27017/
```

## Usage

```bash
python demo.py --ingest            # Ingest documents
python demo.py "your question"     # Ask a question
python demo.py --eval              # Run all evaluations
```

## RAG Pattern: Metadata-Filtered

Auto-detects filters from query keywords and pre-filters by `doc_type`, `department`, `has_code` before vector search.

## Evaluations

| Eval | Measures |
|------|----------|
| **Precision** | Are retrieved docs relevant? (relevant / retrieved) |
| **Recall** | Did we find all relevant docs? (found / total relevant) |
| **Groundedness** | Is the answer supported by context? |
| **Filter Detection** | Does auto-filter detect correct metadata? |

## Structure

```
src/
├── config.py       # Config & patterns
├── db.py           # Shared MongoDB utilities
├── ingestion.py    # Load, chunk, embed
├── retrieval.py    # Vector search + auto-filter
└── generation.py   # RAG chain
evals/
├── precision.py    # Relevant / Retrieved
├── recall.py       # Found / Total Relevant
├── groundedness.py # Generation quality
├── filter_detection.py # Filter accuracy
└── run_all.py      # Run all evals
scripts/
└── init-mongo.js   # MongoDB index setup
documents/          # Your docs
```
