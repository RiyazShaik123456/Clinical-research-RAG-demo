# Clinical Research Assistant (RAG demo)

A personal demo of retrieval-augmented generation with citations. It uses fictional documents and contains no employer code or data. Not for medical use.

## Flow
Upload PDF/Word -> chunk with metadata -> embed -> store (Cosmos DB or memory)

Question -> retrieve (optional `doc_type` filter) -> enough evidence?
- yes: answer with citations
- no: rewrite the query once (Azure only), then refuse

## Run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # optional: add Azure values
python make_samples.py
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs, upload a file from `samples/` with `POST /documents`, then use `POST /ask`.

## Test
```bash
pytest
```

## Limits
- Offline mode matches words only and quotes a passage. It is for trying the code, not judging answer quality.
- Similarity is calculated in Python over all filtered chunks, not with Cosmos DB's vector index.
- A citation shows which passage was used, not that the answer is correct.
- The 0.2 evidence threshold has not been tuned for Azure embeddings.
- Scanned PDFs are not supported, and the API has no authentication.
