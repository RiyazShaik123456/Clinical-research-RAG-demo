import io

from docx import Document
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.graph import NO_ANSWER, build_graph
from app.ingest import split
from app.main import app
from app.models import HashEmbeddings
from app.store import MemoryStore

client = TestClient(app)


def docx_bytes(text):
    buffer = io.BytesIO()
    doc = Document()
    doc.add_paragraph(text)
    doc.save(buffer)
    return buffer.getvalue()


def test_split_respects_size():
    chunks = split("word " * 1000, size=100, overlap=20)
    assert len(chunks) > 1 and all(len(c) <= 100 for c in chunks)


def test_upload_ask_cite_and_filter():
    files = {"file": ("t.docx", docx_bytes("The most common side effect was headache."))}
    assert client.post("/documents", files=files, data={"doc_type": "trial_report"}).json()["chunks"] == 1
    question = {"question": "What was the most common side effect?"}
    reply = client.post("/ask", json=question).json()
    assert "headache" in reply["answer"] and reply["citations"][0]["source"] == "t.docx"
    filtered = client.post("/ask", json={**question, "doc_type": "regulatory"}).json()
    assert filtered == {"answer": NO_ANSWER, "citations": []}


def test_rejects_other_files():
    response = client.post("/documents", files={"file": ("a.txt", b"x")}, data={"doc_type": "publication"})
    assert response.status_code == 400


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def invoke(self, prompt):
        self.calls += 1
        return AIMessage(content=self.reply)


def test_retries_once_then_refuses():
    llm = FakeLLM("new query")
    result = build_graph(MemoryStore(), HashEmbeddings(), llm).invoke({"question": "anything"})
    assert result["answer"] == NO_ANSWER and llm.calls == 1


def test_uncited_answer_is_blocked():
    store, embedder = MemoryStore(), HashEmbeddings()
    store.add([{"text": "headache", "source": "a", "page": 1, "doc_type": "publication",
                "vector": embedder.embed_query("headache")}])
    result = build_graph(store, embedder, FakeLLM("no citation here")).invoke({"question": "headache"})
    assert result["answer"] == NO_ANSWER
