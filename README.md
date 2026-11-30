# HealthCare AI — An Intelligent Multimodal Chatbot for Preliminary Healthcare Assessment

Capstone project (B.Tech CSE, Mohan Babu University, Batch A9-16).
Base paper: Agarwal, Sakthivel & Prakash (2025), *Toward Inclusive Healthcare: An LLM-Based Multimodal
Chatbot for Preliminary Diagnosis*, IEEE Access 13. DOI 10.1109/ACCESS.2025.3594218.

A chatbot that accepts **symptoms as text and/or a photo**, retrieves relevant medical knowledge with
**RAG over a FAISS vector index**, and uses a **multimodal LLM** to return a structured assessment:
possible conditions, an urgency level, follow-up questions, safe next steps, warning signs and the
sources it used, always with a disclaimer.

---

## 0. One-command run and deploy (Windows)

| Command | What it does |
| --- | --- |
| `start.bat` | Installs Python if needed, creates the virtual environment, installs packages, asks for your Groq key the first time, starts the app and opens the browser |
| `deploy.bat` | Uploads the latest code to `github.com/saivishwaksena/healthcare-ai` (needs only Git; GitHub sign-in opens in the browser the first time). Once the repository is imported into Vercel, the live link updates automatically after every run |

Double-click the file, or run `.\start.bat` / `.\deploy.bat` in a terminal in this folder. Run `deploy.bat` again after any change to update the same link. Your `.env` (API key) is never uploaded to GitHub.

## 1. Quick start (run on your laptop)

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (source venv/bin/activate on macOS/Linux)
pip install -r requirements-dev.txt
copy .env.example .env           # Windows   (cp on macOS/Linux), then paste your key(s) into .env
uvicorn app.main:app --reload
```
Open **http://127.0.0.1:8000**.

### Choosing the AI model (`LLM_PROVIDER` in `.env`)
| Provider | Key variable | Default model | Notes |
|---|---|---|---|
| `openai` (default) | `OPENAI_API_KEY` | `gpt-4o-mini` | Same key also powers the embeddings |
| `grok` (xAI) | `XAI_API_KEY` | `grok-4.7` | Check that your model accepts image input in the xAI console |
| `groq` | `GROQ_API_KEY` | `qwen/qwen3.8-27b` | Free tier, accepts images |
| `gemini` | `GEMINI_API_KEY` | `gemini-3.5-flash` | Free tier available |
| `offline` | none | – | Retrieval-only answers, no image analysis |

### Embeddings for RAG (`EMBEDDING_BACKEND`)
| Backend | What it is | Needs |
|---|---|---|
| `openai` (default) | `text-embedding-3-small`, 1536-d vectors | `OPENAI_API_KEY` (or `EMBEDDING_API_KEY` if your chat model is Grok/Groq/Gemini) |
| `tfidf` | Keyword baseline | Nothing. Used automatically if the OpenAI key is missing |
| `sentence-transformers` | Local `all-MiniLM-L6-v2` | `pip install sentence-transformers` (local only, too large for Vercel) |

The FAISS index is built on first start and saved to `data/index/`. It rebuilds by itself when you edit
the knowledge base or change the embedding settings.

---

## 1b. Deploy on Vercel

The project is ready for Vercel. Vercel auto-detects the FastAPI `app` in `app/main.py`, and
`vercel.json` gives the function up to 60 seconds per request.

1. Push the project to a GitHub repository. `.gitignore` keeps `.env` out, so **don't put keys in code**.
2. *(Recommended)* Build the index once locally and commit it, so Vercel doesn't re-embed on every cold start:
   ```bash
   python scripts/build_index.py
   git add data/index && git commit -m "Add FAISS index"
   ```
3. On vercel.com → **Add New Project** → import the repo. Framework preset: **FastAPI** (auto-detected).
4. **Settings → Environment Variables**: add the same names as your `.env`, for example
   `LLM_PROVIDER=grok`, `XAI_API_KEY=...`, `OPENAI_API_KEY=...` (for embeddings).
5. Deploy. Open the `.vercel.app` URL.

How the app is adapted to serverless hosting:
- **Chat memory lives in the browser** and is sent with each request, because separate serverless
  instances don't share memory.
- **Images are resized to 1024 px in the browser** before upload, which keeps requests under Vercel's
  4.5 MB body limit.
- **The index loads from `data/index/`** if committed. Otherwise it is built at cold start and cached in
  `/tmp`, because the rest of Vercel's file system is read-only.
- **Heavy local models (PyTorch / sentence-transformers) are not in `requirements.txt`**, which keeps the
  bundle small.

---

## 1c. What data does the RAG use?

The retrieval data is the **curated Markdown knowledge base in `data/medical_kb/`**. It is **not** a
downloaded dataset, and nothing is fetched from the internet at query time.

| File | Topics |
|---|---|
| `01_fever_and_infections.md` | Fever, cold, flu, COVID-like illness, dengue, malaria, typhoid, chikungunya |
| `02_respiratory.md` | Sore throat, sinusitis, bronchitis, pneumonia, asthma, TB, allergic rhinitis |
| `03_digestive.md` | Gastroenteritis, food poisoning, acidity/GERD, constipation, IBS, appendicitis, jaundice |
| `04_skin.md` | Acne, eczema, contact dermatitis, ringworm, psoriasis, hives, cellulitis, chickenpox, scabies, burns, bites, mole changes |
| `05_head_eye_ear.md` | Tension headache, migraine, dangerous headaches, conjunctivitis, stye, ear infection, toothache, mouth ulcers |
| `06_chronic_conditions.md` | Diabetes, hypertension, anaemia, thyroid, obesity, joint pain, back pain |
| `07_urinary_and_womens_health.md` | UTI, kidney stones, period pain, PCOS, vaginal infections, pregnancy warning signs |
| `08_emergencies_and_first_aid.md` | Heart attack, stroke, breathing difficulty, anaphylaxis, dehydration, heat stroke, seizures, head injury, wounds, poisoning, India helplines |
| `09_mental_health_and_general.md` | Anxiety, depression, insomnia, stress, fatigue, vitamin deficiencies, dizziness, medicine safety |

That is 9 documents, 76 topics, about 78 chunks after splitting. Each topic follows the same fields
(category, symptoms, causes, self-care, when to see a doctor, red flags), plus everyday words people use
("loose motions", "burning when I pee") so lay descriptions match.

The content summarises widely accepted public-health guidance (WHO, NHS, CDC, MoHFW-style advice) and
was written for this project. **Have your guide review it, and cite the sources you verify it against.**

To grow it, add `.md` files in the same format (see section 4). Good public sources to build from:
MedlinePlus, NHS Health A–Z, WHO fact sheets, the MoHFW / National Health Portal, or the NIH
**MedQuAD** dataset of about 47,000 medical question–answer pairs.

---

## 2. Architecture

```mermaid
flowchart LR
    U[User: text + image] --> UI[Web chat UI]
    UI -->|POST /api/chat| S[Safety red-flag screen]
    S --> V[Multimodal LLM: image -> visual findings]
    V --> Q[Query builder: text + findings + recent turns]
    Q --> R[FAISS semantic search, top-k chunks]
    KB[(Curated medical KB, Markdown)] --> P[Preprocess -> chunk -> embed] --> F[(FAISS index)]
    F --> R
    R --> G[Multimodal LLM generation with context + chat history, JSON output]
    G --> VAL[Validate + safety post-processing]
    VAL --> UI
```

| Stage | File | What it does |
|---|---|---|
| Knowledge base | `data/medical_kb/*.md` | 9 documents, 76 topics (fever, infections, respiratory, digestive, skin, eye/ear, chronic, women's health, emergencies, mental health) |
| Preprocessing and chunking | `app/knowledge_base.py` | Splits documents by topic (`## heading`), then into ~900-character chunks with 150-character overlap on sentence boundaries. Each chunk is prefixed with its document and topic title before embedding |
| Embeddings | `app/embeddings.py` | OpenAI `text-embedding-3-small` (1536-d) by default; local MiniLM or TF-IDF as alternatives. L2-normalised vectors |
| Vector DB | `app/knowledge_base.py` | `faiss.IndexFlatIP` (cosine similarity), saved to `data/index/`. Results are de-duplicated per topic and filtered by a minimum score |
| Multimodal LLM | `app/llm.py` | OpenAI, xAI Grok, Groq, Gemini or offline behind one interface. JSON-mode output |
| Image handling | `app/main.py`, `app/chatbot.py` | Validates the type and size, fixes rotation, resizes to 1024 px, then (1) turns the image into text findings used for retrieval and (2) sends the image itself to the LLM for the final answer |
| Context and memory | `app/chatbot.py` | Last 6 turns of chat history, kept in the browser and sent with each request. Short follow-ups ("since 3 days") are combined with earlier messages for retrieval |
| Prompting | `app/prompts.py` | System prompt enforcing citations [S1], no prescription doses, follow-up questions, cautious urgency and a fixed JSON schema |
| Safety | `app/safety.py` | Rule-based detection of emergencies (cardiac, stroke, breathing, anaphylaxis, seizure, bleeding, poisoning, meningitis, self-harm). It runs before the LLM and can only raise urgency, never lower it. Shows India helplines 112 / 108 / Tele-MANAS 14416 |
| API | `app/main.py` | FastAPI: `/api/chat`, `/api/status`, `/api/reset`, `/api/search` |
| UI | `static/` | Chat with image upload (button, drag-and-drop or paste), urgency badges, condition cards, clickable follow-up questions, citation chips that open sources, a session dashboard, a downloadable summary, a consent screen and a mobile layout |

### How the design answers the limitations in the abstract
| Limitation (from abstract) | How it is handled |
|---|---|
| Response variability | Low temperature (0.3), a fixed JSON schema, and server-side validation that clamps every field |
| Dependence on KB quality and completeness | Curated, topic-structured KB with source citations shown to the user, a minimum-similarity cutoff, and the model is told to say so when the context does not cover the question |
| Limited interpretation of complex images | The prompt tells the model to describe only what is visible and to state that images cannot confirm a condition. Image findings are shown separately |
| No validation against clinical diagnosis | Urgency triage plus a red-flag layer, a disclaimer on every answer, and `scripts/evaluate.py` for measurable retrieval and safety metrics |

---

## 3. Evaluation

```bash
python scripts/evaluate.py
```
This runs 30 symptom queries written in everyday language (for example "loose motions", "burning when I
pee") against known answers, and 20 messages for the red-flag detector.

Results with the TF-IDF fallback (measured during development):

| Metric | TF-IDF baseline |
|---|---|
| Retrieval Hit@1 | 80.0 % |
| Retrieval Hit@4 | 90.0 % |
| MRR | 0.844 |
| Red-flag recall | 10 / 10 |
| Red-flag false positives | 0 / 10 |

Run it again with `EMBEDDING_BACKEND=openai` (the default) and put both columns in your
report as a keyword-vs-semantic retrieval comparison. Semantic embeddings usually do better on
paraphrased symptoms such as "shivering fever every other day" → Malaria.

Unit and API tests:
```bash
pytest -q      # 7 tests, no keys needed
```

---

## 3b. Evaluation dashboard and collecting results

- **In the app:** open http://127.0.0.1:8000/evaluation, or use the "Evaluation" link in the sidebar. Click a button to run an
  evaluation; the log streams live, and the tables, KPI cards and charts update when it finishes.
- **From the terminal:** `python evaluation/run_all.py` runs everything your `.env` allows (add `--quick` to skip the
  chunk-size test). Results go to `results/`, with all tables in `results/summary.md`.

## 4. Extending the knowledge base
Add a `.md` file to `data/medical_kb/` in the same format:
```markdown
# Document title
## Condition name
Category: ...
Common symptoms: ...
Self-care: ...
When to see a doctor: ...
Red flags: ...
```
Restart the server and the index rebuilds automatically (or run `python scripts/build_index.py`).

**Important for your report:** the included KB is a summary of widely accepted public health
guidance (WHO, NHS, CDC, ICMR / MoHFW style advice) written for this project. Before submission, have
your guide review it, and cite the specific sources you check it against.

## 5. Project structure
```
healthcare-ai/
├── app/
│   ├── main.py            FastAPI server and image preprocessing
│   ├── chatbot.py         RAG + LLM orchestration, session memory
│   ├── knowledge_base.py  loading, chunking, FAISS index
│   ├── embeddings.py      OpenAI / sentence-transformers / TF-IDF
│   ├── llm.py             Gemini, OpenAI-compatible, offline providers
│   ├── prompts.py         system and image prompts
│   ├── safety.py          emergency red-flag rules, disclaimer
│   └── config.py          settings from .env
├── data/medical_kb/       curated medical documents
├── static/                index.html, style.css, app.js
├── scripts/               build_index.py, evaluate.py
├── tests/                 pytest suite
├── requirements.txt       app dependencies (what Vercel installs)
├── requirements-dev.txt   + test tools
├── vercel.json
└── .env.example
```

## 6. API
| Method | Endpoint | Body | Purpose |
|---|---|---|---|
| POST | `/api/chat` | form: `session_id`, `message`, optional `image` | One chat turn, returns the structured assessment |
| GET | `/api/status` | – | Model, provider and KB statistics |
| POST | `/api/reset` | form: `session_id` | Clear chat memory |
| GET | `/api/search?q=...` | – | See raw retrieval results (useful for the demo or viva) |

Interactive API docs: http://127.0.0.1:8000/docs

---
*HealthCare AI provides preliminary information only and is not a substitute for professional
medical advice, diagnosis or treatment.*
