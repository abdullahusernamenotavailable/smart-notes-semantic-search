import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
import chromadb

load_dotenv()

app = FastAPI()

GEMINI_MODEL_NAME = "gemini-2.5-flash"

# --------------------------
# Notes
# --------------------------

notes = [
    "This is a sample note. You can add your own notes here.",
    "Remember to review your notes regularly to retain information.",
    "Use tags to organize your notes and make them easier to find.",
    "You can also add images and links to your notes for better context.",
]

# --------------------------
# ChromaDB
# --------------------------

chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="notes"
)

try:
    collection.add(
        documents=notes,
        ids=["1", "2", "3", "4"]
    )
except Exception:
    pass

# --------------------------
# Gemini
# --------------------------

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found")

gemini_client = genai.Client(api_key=api_key)

# --------------------------
# Retrieval
# --------------------------

def search_notes(query: str, top_k: int = 3):

    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    matches = []

    for doc in results["documents"][0]:
        matches.append({
            "note": doc
        })

    return matches

# --------------------------
# Routes
# --------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to Smart Notes!"
    }


@app.get("/about")
def about():
    return {
        "message": "Smart Notes is a RAG application built with FastAPI, ChromaDB and Gemini."
    }


@app.get("/notes")
def list_notes():
    return {
        "notes": notes
    }


@app.get("/search")
def search(query: str):

    return {
        "query": query,
        "top_matches": search_notes(query)
    }


@app.get("/ask")
def ask(question: str):

    top_matches = search_notes(question)

    context = "\n".join(
        result["note"]
        for result in top_matches
    )

    prompt = f"""
You are a helpful assistant that answers questions only from the provided notes.

Notes:
{context}

Question:
{question}

Answer:
"""

    try:

        response = gemini_client.models.generate_content(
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