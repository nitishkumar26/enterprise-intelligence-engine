# Enterprise Intelligence Engine

A production-grade, multi-turn **Agentic RAG Platform** designed to eliminate hallucinations and natively parse massive, unstructured corporate data collections (such as 10-K financial filings, policy guidelines, and internal strategy decks).

Most basic RAG applications use naive, linear pipelines that break instantly under shorthand conversational shifts or multi-turn context tracking. This engine solves those real-world production hurdles by combining an orchestrated state graph with a standalone context-expansion rewriter layer and two-stage retrieval metrics.

---

## 🏗️ Architectural Deep-Dive & Core Design Choices

Rather than using a fragile sequential loop, the engine structures its data processing layers using an orchestrated state machine:

```text
  [User Shorthand Input] 
           │
           ▼
┌──────────────────────────────────────┐
│ 🔮 Query Expansion Node              │ <── Checks last 3 message vectors
└──────────────────────────────────────┘
           │ (Fleshes out dense terms, e.g., "What was in 2025?")
           ▼
┌──────────────────────────────────────┐
│ 📦 Local Vector DB Retrieval (Qdrant) │ <── Pulls top 10 relevant text chunks
└──────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────┐
│ 🔍 Cross-Encoder Reranker (FlashRank)│ <── Filters context noise down to top 3
└──────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────┐
│ 🧠 Deterministic Inference Node (Groq)│ <── Anchored completely to local context
└──────────────────────────────────────┘
           │
           ▼
     [Final Output]

```

* **Ingestion (Semantic Chunking):** Instead of separating documents arbitrarily every 500 characters (which destroys dense financial tables), the system maps semantic distances between sentences, breaking text zones only when underlying contextual meanings shift.
* **Query Expansion Layer (The Follow-up Fix):** Solves the classic RAG breakdown where users ask lazy questions like *"What was in 2025?"* right after asking about revenue. An ultra-fast upstream inference step looks back at conversational message history and translates the phrase into a descriptive standalone target vector: `"NVIDIA annual report revenue fiscal year 2025"`.
* **Two-Stage Retrieval & Cross-Encoding:** To optimize token utilization and maximize precision, raw queries scan a local persistent **Qdrant Vector DB** to extract 10 data nodes. These are passed through a local CPU-bound **FlashRank Reranker** to discard irrelevant data segments, sending only the definitive top 3 contexts to the LLM.
* **Stateful Edge Orchestration (LangGraph):** Built as a state graph tracking dynamic message states across threads. Conversational history windows are managed recursively (`state["messages"][-3:]`), ensuring the model seamlessly tracks personal parameters (like the user's name) without introducing token bloat or history leakage.
* **Deterministic Privacy Posture:** Programmed to explicitly decouple public web traffic from local knowledge pipelines. Out-of-bounds inputs (like sports stats or public rumors) trigger clean, immediate enterprise-level refusals: *"I cannot find that specific information in the secure corporate knowledge base."*

---

## 🛠️ Project Workspace & Tech Stack

```text
enterprise-intelligence-engine/
│
├── data/                    # Local corporate source files (PDFs, Markdown)
├── qdrant_storage/          # Persistent local vector database binaries
│
├── ingest.py                # Extracts text blocks and runs Semantic Chunking
├── query.py                 # Compiles Qdrant embeddings and FlashRank pipelines
├── agent.py                 # Structures Query Expansion and LangGraph nodes
├── app.py                   # Multi-turn Streamlit User Interface 
├── .gitignore               # Keeps caches out of source control
└── requirements.txt         # Production dependency manifest

```

**Core Frameworks:** Python, LangGraph, Qdrant Client, FlashRank, HuggingFace Transformers (`BAAI/bge-small-en-v1.5`), Groq SDK (`llama-3.1-8b-instant`), Streamlit, PyPDF.

---

## 🚀 Step-by-Step Installation & Operations

### 1. Workspace Configuration

Clone the project repository and initialize your libraries inside a clean Python virtual environment:

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install locked dependencies
pip install -r requirements.txt

```

### 2. Knowledge Ingestion

Drop your corporate operational files, 10-K financial filings, or internal wikis directly inside the `./data` folder, then run the parser:

```bash
python ingest.py

```

*(This initializes a local persistent vector database storage engine inside the `./qdrant_storage` directory).*

### 3. Launching the Enterprise Dashboard

Run the Streamlit application server to spin up your visual browser interface:

```bash
streamlit run app.py

```

---

## 💡 Practical Engineering Insights Gained

1. **Vector DBs are Blind to History:** Vector lookups treat every user input as an isolated, contextless string. Upstream query rewriters are absolutely mandatory to make conversational chat interfaces viable for non-technical enterprise users.
2. **Context Partitioning Prevents Hallucinations:** Slicing chat message histories explicitly away from structured system context maps prevents smaller open-weight models (like Llama 8B) from panicking over pre-training cutoffs, stabilizing responses.