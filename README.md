RAG Pipeline

A Retrieval-Augmented Generation (RAG) system built from scratch: PDF ingestion, chunking, embedding, vector storage, retrieval, and grounded answer generation — with a chat-style Streamlit interface.

What it does


Loads a folder of research PDFs and indexes them into a local vector database
Answers natural-language questions using only the content of those documents (no hallucinated answers from general model knowledge)
Correctly refuses to answer when the question isn't covered by the indexed documents
Supports follow-up questions in a chat-style interface, with conversation history in the sidebar
Runs 100% locally and free — no API keys, no cloud costs


Architecture

Indexing (offline, one-time):

PDFs → chunk (800 chars, 80 overlap) → embed → store in ChromaDB

Query (per question):

question → embed → retrieve top-6 similar chunks → build grounded prompt → generate answer (local LLM)

Tech stack

ComponentToolLanguagePython 3.11FrameworkLangChainEmbeddingsHuggingFace all-MiniLM-L6-v2 (local, free)Vector DBChromaDB (local, persistent)LLMOllama — llama3.2 (local, free)UIStreamlit

Project files

FilePurposeingest.pyLoads all PDFs in papers/, chunks them, embeds them, stores them in ChromaDBquery.pyTerminal-based Q&A tool (retrieval + generation, no UI)app.pyStreamlit chat interface — main demo entry point

Setup

1. Clone this repo and set up a virtual environment (Python 3.11 recommended):

python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

2. Install dependencies:

pip install -r requirements.txt

3. Install and start Ollama, then pull the model:

ollama pull llama3.2

Ollama itself must be installed separately — see ollama.com/download.

4. Add source PDFs. Create a papers/ folder in the project root and add these 3 papers (used for this trial task):


https://arxiv.org/pdf/2312.10997 — Retrieval-Augmented Generation for Large Language Models: A Survey
https://arxiv.org/pdf/2501.09136 — Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG
https://arxiv.org/pdf/2504.14891 — Retrieval Augmented Generation Evaluation in the Era of Large Language Models


5. Run ingestion once:

python ingest.py

6. Launch the app:

streamlit run app.py

Key design decisions


Chunk size 800 / overlap 80 — increased from an initial 500/50 after testing showed multi-part questions needed more context per chunk to retrieve full sections.
TOP_K = 6 — increased from 4 for the same reason; improved coverage on harder questions without excessive noise.
Local LLM over API — chosen for zero cost and no external dependency, appropriate for a self-contained trial task.


Validation notes

Testing distinguished two different kinds of failure:


Retrieval failure — the right chunks were never found (fixed in this project by rephrasing a question to match the source paper's own terminology).
Generation failure — the right chunks were retrieved, but the local model still misread the content (observed specifically with table-structured text, a known weakness of small local models).


Negative rejection (correctly refusing to answer out-of-scope or unsupported questions) was tested and passed consistently.

Known limitations


Semantic search can miss relevant content when question phrasing diverges from the source document's own wording.
The local 3B-parameter model struggles with table-structured content and complex multi-step comparisons.
No formal retrieval metrics (precision@k, recall) computed yet — validation is currently based on manually written test questions.
Follow-up questions use conversation history for generation, but retrieval itself still only searches based on the current question's literal wording.


Possible next steps


Swap in a larger LLM (Claude, GPT-4o-mini, or llama3.1:8b) to test whether the generation failure resolves
Add a small hand-labeled Q&A set to compute retrieval precision/recall formally
Try hybrid retrieval (keyword + semantic) to reduce vocabulary-mismatch misses
Structure-aware chunking (splitting by section headers/tables) instead of fixed character count
