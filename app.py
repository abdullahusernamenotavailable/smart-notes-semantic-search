from fastapi import FastAPI

app = FastAPI()

notes = [
    "This is a sample note. You can add your own notes here.",
    "Remember to review your notes regularly to retain information.",
    "Use tags to organize your notes and make them easier to find.",
    "You can also add images and links to your notes for better context.",
]

@app.get("/")
def home():
    return {"message": "Welcome to Smart Notes! Use the /notes endpoint to view your notes."}

@app.get("/about")
def about():
    return {"message": "Smart Notes is a simple note-taking application built with FastAPI."}

from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

note_embeddings = model.encode(notes)

import numpy as np

def cosine_similarity(b, a):
    return np.dot(b,a)/ (np.linalg.norm(b) * np.linalg.norm(a))

@app.get("/search")
def search(query: str):

    query_embedding = model.encode(query)

    results = []

    for note, embedding in zip(notes, note_embeddings):

        score = cosine_similarity(
            query_embedding,
            embedding
        )

        if score > best_score:
            best_score = score
            best_note = note

        results.append({
            "note": note,
            "score": float(score)
        })

    results.sort(
    key=lambda x: x["score"],
    reverse=True
    )
    
    return {
    "query": query,
    "top_matches": results[:3]
}