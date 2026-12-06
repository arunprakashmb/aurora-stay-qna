
import json
import os
import sqlite3
from pathlib import Path
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rag_utils import retrieve, rag
from quality import summarize_decisions

BASE = Path(__file__).resolve().parent
QUALITY_LOG = Path(os.environ.get("QUALITY_LOG_PATH", str(BASE / "quality_events.sqlite3")))
rag_api = Flask("Aurora Stay API")
embeddings = HuggingFaceEmbeddings(
    model_name="HarishMaths/Hotel-Policy-Embedding", model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = FAISS.load_local(str(BASE / "faiss_index"), embeddings, allow_dangerous_deserialization=True)


def record_quality(decision):
    QUALITY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(QUALITY_LOG) as db:
        db.execute("CREATE TABLE IF NOT EXISTS quality_events (created_at TEXT DEFAULT CURRENT_TIMESTAMP, decision TEXT NOT NULL)")
        # Store quality outcomes only, without questions, credentials, or answer text.
        record = {key: decision[key] for key in ("routing", "scores", "composite_score", "scoring_errors")}
        db.execute("INSERT INTO quality_events(decision) VALUES (?)", (json.dumps(record),))


def inputs():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("query"), str) or not data["query"].strip():
        raise ValueError("Provide a non-empty query in a JSON object.")
    k = data.get("k", 3)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 10:
        raise ValueError("k must be an integer from 1 to 10.")
    return data, k


@rag_api.errorhandler(ValueError)
def invalid_request(error):
    return jsonify({"error": str(error)}), 400


@rag_api.get("/")
def home():
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.get("/v1/quality_summary")
def quality_summary():
    if not QUALITY_LOG.exists():
        return jsonify(summarize_decisions([]))
    with sqlite3.connect(QUALITY_LOG) as db:
        records = [json.loads(row[0]) for row in db.execute("SELECT decision FROM quality_events")]
    return jsonify(summarize_decisions(records))


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    data, k = inputs()
    return jsonify({"query": data["query"], "k": k,
                    "relevant_chunks": retrieve(query=data["query"], k=k, vectorstore=vectorstore)})


def scored_answer(include_chunks):
    data, k = inputs()
    decision = rag(query=data["query"], k=k, model_name=data.get("model_name", "gpt-4o-mini"),
                   temperature=data.get("temperature", 0), top_p=data.get("top_p", 1),
                   max_tokens=data.get("max_tokens", 512), vectorstore=vectorstore, return_details=True)
    record_quality(decision)
    payload = {**decision, "query": data["query"], "k": k}
    if not include_chunks:
        payload.pop("relevant_chunks", None)
    return jsonify(payload)


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    return scored_answer(True)


@rag_api.post("/v1/answer")
def answer():
    return scored_answer(False)


if __name__ == "__main__":
    rag_api.run(debug=False)
