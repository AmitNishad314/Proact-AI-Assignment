# RAG Q&A Assistant: India's Health Transformation (PIB)

Ask questions about the PIB backgrounder
[*India's Health Transformation*](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2)
and get short answers grounded **only** in that document, using semantic search + RAG.

## Screenshots

| AB-PMJAY | ABHA | PM-ABHIM |
|---|---|---|
| ![AB-PMJAY answer](docs/answer_ab_pmjay.png) | ![ABHA answer](docs/answer_abha.png) | ![PM-ABHIM answer](docs/answer_pm_abhim.png) |

Each answer carries `[n]` citations, and the *Chunks used* panel shows the source sections with similarity scores.

## How it works (end to end)

```
PIB page --> clean text blocks --> sections --> 200-500 word chunks
                                                     |
                                              embeddings (bge-small)
                                                     |
question --> embed --> cosine similarity vs. all chunks --> top-6 chunks
                                                     |
                      strict prompt (question + chunks) --> Gemini --> answer + [n] citations
```

### 1. Ingestion and chunking (`pibrag/ingestion.py`, `pibrag/chunking.py`)
- The page is downloaded with `requests` and parsed with BeautifulSoup. Headings, paragraphs and list items are
  extracted in order. Scripts, menus and footers are dropped.
- Headings on this page are mostly bold `<p>` tags rather than `<h*>` tags, so they are detected from formatting
  (mostly-bold or short title-like lines; list items are never headings).
- Nested bullet lists keep the parent bullet's own text and each sub-bullet separately.
- Everything from the *References* heading onward (about 90 link-only lines) is removed.
- Text is grouped under its nearest heading. Small neighbouring sections are merged and large ones are split at
  paragraph boundaries so every chunk is **200-500 words** (result: 20 chunks, 200-393 words each).
  Each chunk keeps its section title(s), e.g. *Pillar 3: Pandemic Preparedness Through PM-ABHIM*.

### 2. Embeddings: how and where they are stored
- Model: `BAAI/bge-small-en-v1.5` (384 dimensions, 512-token limit), run locally with `sentence-transformers`.
- Each chunk is embedded as `"<section title>. <text>"` and L2-normalised.
- Stored in `data/embeddings.npy` (shape 20 x 384, float32); chunk text and titles in `data/chunks.json`.
  With about 20 chunks a NumPy matrix is enough, so no vector database is used.

### 3. Semantic search + RAG (`pibrag/retrieval.py`, `pibrag/generation.py`)
- The question is embedded (with BGE's recommended query prefix) and compared with every chunk by dot product,
  which equals cosine similarity because the vectors are normalised. The top **6** chunks are returned.
- The prompt contains the numbered chunks and the question. The system prompt tells the model to use only the
  context, never guess numbers, cite sources as `[n]`, and reply *"The PIB document does not contain this
  information."* when the answer is missing. Temperature is 0.
- LLM: Google Gemini (free tier), default model set in `pibrag/config.py`.

### 4. Interface
- `cli.py`: terminal Q&A that prints the answer and the sources used.
- `app.py`: Streamlit page with the answer and expandable chunks (section title, similarity score, full text).

## Evaluation

`evaluation/questions.json` holds 22 hand-written questions (18 answerable, 4 that the document cannot answer).
For answerable questions, retrieval counts as a hit if a retrieved chunk contains a fixed key phrase from the answer.

| Retrieval mode | Top-k | hit@1 | Answer chunk in top-k |
|---|---|---|---|
| **Semantic only (required pipeline)** | 4 | 15/18 (83%) | 16/18 (89%) |
| **Semantic only (required pipeline)** | **6 (default)** | 15/18 (83%) | **18/18 (100%)** |
| Hybrid: semantic + BM25 (optional extra) | 4 | 17/18 (94%) | 18/18 (100%) |
| Hybrid: semantic + BM25 (optional extra) | 6 | 17/18 (94%) | 18/18 (100%) |

- **Refusals: 4/4.** The system declined NASA's budget, the current Health Minister, the AB-PMJAY 2026-27 budget
  and the 2021-23 maternal mortality ratio. The last two appear only inside chart images in the original page.
- With semantic search only, two answers sit low in the ranking (JSSK at rank 5, "Cough Against TB" at rank 6),
  so the default top-k is 6. Hybrid search is **off by default**; enable it with `USE_HYBRID = True` in
  `pibrag/config.py`.
- This is a small, author-written sanity check, not a benchmark. Full generated answers are in
  `evaluation/results.md`.

## Setup and run

Requires Python 3.9+.

```bash
git clone https://github.com/AmitNishad314/Proact-AI-Assignment.git
cd Proact-AI-Assignment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Free key from https://aistudio.google.com/apikey (create it in AI Studio)
echo 'GEMINI_API_KEY=your_key_here' > .env

python -m pibrag.build_index     # download, chunk, embed, save to data/
python cli.py                    # terminal interface
streamlit run app.py             # web interface
python -m evaluation.run_eval            # retrieval evaluation (no API calls)
python -m evaluation.run_eval --generate # also test answers and refusals (uses the API)
```

If Google retires the default model, override it without editing code:
`LLM_MODEL=<model-name> python cli.py`.

## Project layout

```
pibrag/
  config.py        settings (URL, chunk limits, models, top-k, hybrid flag)
  ingestion.py     download + clean the PIB page
  chunking.py      sections -> 200-500 word chunks
  embeddings.py    embedding model wrapper
  retrieval.py     semantic search (optional BM25 hybrid)
  generation.py    prompt + Gemini call
  build_index.py   runs ingestion -> chunking -> embedding
cli.py, app.py     interfaces
evaluation/        question set, evaluation script, saved answers
data/              chunks.json, embeddings.npy
docs/              screenshots, implementation note
```

## Known limitations
- Numbers shown only inside the page's chart images are not captured, because only text is ingested.
- The source contradicts itself in places (generic medicines "50-90%" in the summary vs "50-80%" in the body);
  the assistant reports what the document says without resolving it.
- Evaluation is small and keyword-based.
