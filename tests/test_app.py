"""Run with:  LLM_PROVIDER=offline EMBEDDING_BACKEND=tfidf pytest -q"""
import io
import os

os.environ["LLM_PROVIDER"] = "offline"
os.environ["EMBEDDING_BACKEND"] = "tfidf"

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.chatbot import HealthChatbot  # noqa: E402
from app.knowledge_base import _split_long, load_documents  # noqa: E402
from app.llm import parse_json  # noqa: E402
from app.main import app  # noqa: E402
from app.safety import check_red_flags  # noqa: E402


def test_documents_chunked_with_headers():
    chunks = load_documents()
    assert len(chunks) > 50
    assert all(c.section and c.text for c in chunks)


def test_split_long_respects_size():
    text = "Sentence number one is here. " * 100
    parts = _split_long(text, 300, 50)
    assert len(parts) > 1 and all(len(p) <= 350 for p in parts)


def test_red_flags():
    assert check_red_flags("severe chest pain spreading to left arm")["category"] == "cardiac"
    assert check_red_flags("I want to end my life")["category"] == "self_harm"
    assert check_red_flags("mild headache after work") is None


def test_parse_json_handles_code_fences():
    assert parse_json('```json\n{"summary": "hi"}\n```')["summary"] == "hi"
    assert parse_json('Sure! {"summary": "x"} done')["summary"] == "x"
    assert parse_json("not json")["_unparsed"]


def test_validate_clamps_bad_values():
    out = HealthChatbot._validate({"urgency": "PANIC", "possible_conditions": [{"name": "A", "likelihood": "??"}]})
    assert out["urgency"] == "consult_doctor"
    assert out["possible_conditions"][0]["likelihood"] == "medium"


def test_api_end_to_end():
    with TestClient(app) as client:
        assert client.get("/api/status").json()["knowledge_base"]["num_chunks"] > 0
        r = client.post("/api/chat", data={"session_id": "t1", "message": "burning while urinating"})
        assert r.status_code == 200
        body = r.json()
        assert body["sources"] and body["urgency"] in {"self_care", "consult_doctor", "urgent", "emergency"}

        # emergency text always escalates
        r = client.post("/api/chat", data={"session_id": "t1", "message": "I have crushing chest pain"})
        assert r.json()["urgency"] == "emergency" and r.json()["alert"]

        # image upload is accepted and resized
        buf = io.BytesIO()
        Image.new("RGB", (2000, 1500), (200, 80, 80)).save(buf, format="PNG")
        r = client.post("/api/chat", data={"session_id": "t2", "message": "red rash on arm"},
                        files={"image": ("rash.png", buf.getvalue(), "image/png")})
        assert r.status_code == 200

        # bad file type rejected
        r = client.post("/api/chat", data={"session_id": "t2", "message": "x"},
                        files={"image": ("a.txt", b"hello", "text/plain")})
        assert r.status_code == 400


def test_client_side_history_is_used():
    with TestClient(app) as client:
        hist = '[{"role":"user","content":"burning while urinating"},{"role":"assistant","content":"Possible UTI."}]'
        r = client.post("/api/chat", data={"session_id": "fresh-instance", "message": "since 2 days", "history": hist})
        assert r.status_code == 200
        body = r.json()
        assert len(body["history_append"]) == 2
        # the short follow-up is combined with the earlier message for retrieval
        assert any("Urinary" in s["section"] for s in body["sources"])
