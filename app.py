import os
import re
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai

load_dotenv()

app = FastAPI()

GEMINI_MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

notes = [
    "This is a sample note. You can add your own notes here.",
    "Remember to review your notes regularly to retain information.",
    "Use tags to organize your notes and make them easier to find.",
    "You can also add images and links to your notes for better context.",
]


@lru_cache
def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


@lru_cache
def get_vocabulary() -> list[str]:
    vocabulary = sorted({token for note in notes for token in tokenize(note)})
    return vocabulary


def local_encode(text: str) -> np.ndarray:
    tokens = tokenize(text)
    vocabulary = get_vocabulary()
    counts = np.zeros(len(vocabulary), dtype=float)

    if not tokens:
        return counts

    token_counts: dict[str, int] = {}
    for token in tokens:
        token_counts[token] = token_counts.get(token, 0) + 1

    for index, token in enumerate(vocabulary):
        counts[index] = token_counts.get(token, 0)

    return counts


@lru_cache
def get_embedding_model():
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception:
        return None


def encode_text(text: str) -> np.ndarray:
    embedding_model = get_embedding_model()
    if embedding_model is None:
        return local_encode(text)
    return embedding_model.encode(text)


@lru_cache
def get_note_embeddings() -> np.ndarray:
    return np.array([encode_text(note) for note in notes])


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator == 0:
        return 0.0
    return float(np.dot(vector_a, vector_b) / denominator)


def search_notes(query: str, top_k: int = 3) -> list[dict[str, float | str]]:
    query_embedding = encode_text(query)
    results = []

    for note, embedding in zip(notes, get_note_embeddings()):
        results.append(
            {
                "note": note,
                "score": cosine_similarity(query_embedding, embedding),
            }
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found")

client = genai.Client(api_key=api_key)


@app.get("/")
def home():
    return {"message": "Welcome to Smart Notes! Use the /notes endpoint to view your notes."}


@app.get("/about")
def about():
    return {"message": "Smart Notes is a simple note-taking application built with FastAPI."}


@app.get("/notes")
def list_notes():
    return {"notes": notes}


@app.get("/search")
def search(query: str):
    return {
        "query": query,
        "top_matches": search_notes(query),
    }


@app.get("/ask")
def ask(question: str):
    top_matches = search_notes(question)

    context = "\n".join(
        result["note"] for result in top_matches
    )

    prompt = f"""
You are a helpful assistant that answers questions based only on the provided notes.

Notes:
{context}

Question:
{question}

Answer:
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )

        return {
            "question": question,
            "answer": response.text,
            "context": context,
        }

    except Exception as exc:
        print("FULL GEMINI ERROR:", repr(exc))

        raise HTTPException(
            status_code=502,
            detail=f"Gemini request failed: {exc}",
        )
