from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.graph import build_graph
from app.ingest import chunk_document
from app.models import chat_model, embeddings
from app.store import build_store

DocType = Literal["trial_report", "regulatory", "publication"]
MAX_BYTES = 10_000_000

app = FastAPI(title="Clinical Research RAG (demo)")
store, embedder = build_store(), embeddings()
graph = build_graph(store, embedder, chat_model())


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_type: Optional[DocType] = None


@app.post("/documents")
def upload(file: UploadFile = File(...), doc_type: DocType = Form(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is too large")
    try:
        chunks = chunk_document(file.filename, data, doc_type)
    except Exception as exc:
        raise HTTPException(400, f"Could not read file: {type(exc).__name__}")
    if not chunks:
        raise HTTPException(400, "No text found (scanned PDFs are not supported)")
    for chunk, vector in zip(chunks, embedder.embed_documents([c["text"] for c in chunks])):
        chunk["vector"] = vector
    store.add(chunks)
    return {"file": file.filename, "chunks": len(chunks)}


@app.post("/ask")
def ask(body: Question):
    result = graph.invoke({"question": body.question, "doc_type": body.doc_type})
    return {"answer": result["answer"], "citations": result["citations"]}
