
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import re


# =====================================
# 1. PROJECT CONFIGURATION
# =====================================
import sys

BASE_DIR = Path(
    getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)
)

app = FastAPI(
    title="BookFinder API",
    description="Hybrid Machine Learning Book Recommendation System",
    version="1.0.0"
)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


# =====================================
# 2. LOAD TRAINED MODELS
# =====================================

collab = joblib.load(BASE_DIR / "models" / "book_model.pkl")
content = joblib.load(BASE_DIR / "models" / "content_model.pkl")

# Collaborative filtering model
model = collab["model"]
user_features = collab["user_features"]
matrix = collab["matrix"]
user_to_idx = collab["user_to_idx"]

# Content-based model
books = content["books"].copy()
book_ids = [str(isbn) for isbn in content["book_ids"]]
content_matrix = content["content_matrix"]

books["ISBN"] = books["ISBN"].astype(str)

isbn_to_idx = {
    isbn: index
    for index, isbn in enumerate(book_ids)
}


# =====================================
# 3. REQUEST MODEL
# =====================================

class RecommendationRequest(BaseModel):
    isbn: str
    user_id: str = ""


# =====================================
# 4. HELPER FUNCTIONS
# =====================================

def normalize_scores(scores):

    scores = np.asarray(scores, dtype=float)

    minimum = scores.min()
    maximum = scores.max()

    if maximum == minimum:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


def normalize_title(title):

    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(title).lower()
    )


def safe_text(value, fallback="Unknown"):

    if pd.isna(value):
        return fallback

    return str(value).strip()


def book_details(book):

    cover = book.get("Image-URL-M", "")

    if pd.isna(cover):
        cover = ""

    return {
        "isbn": str(book["ISBN"]),
        "title": safe_text(book["Book-Title"]),
        "author": safe_text(book["Book-Author"]),
        "year": safe_text(book["Year-Of-Publication"]),
        "publisher": safe_text(book.get("Publisher", "")),
        "cover": str(cover)
    }


# =====================================
# 5. HOME PAGE
# =====================================

@app.get("/", response_class=HTMLResponse)
def home():

    html_path = BASE_DIR / "templates" / "index.html"

    if not html_path.exists():
        raise HTTPException(
            status_code=404,
            detail="index.html not found"
        )

    return html_path.read_text(encoding="utf-8")


# =====================================
# 6. SEARCH BOOK API
# =====================================

@app.get("/api/search")
def search_books(q: str = ""):

    query = q.strip()

    if len(query) < 2:
        return []

    matches = books[
        books["Book-Title"].astype(str).str.contains(
            query,
            case=False,
            regex=False,
            na=False
        )
    ].copy()

    # Prefer English books
    if "is_english" in matches.columns:

        english = matches[
            matches["is_english"] == True
        ]

        if not english.empty:
            matches = english

    # Remove duplicate titles
    matches["normalized"] = matches["Book-Title"].apply(
        normalize_title
    )

    matches = matches.drop_duplicates(
        subset="normalized"
    ).head(12)

    return [
        book_details(row)
        for _, row in matches.iterrows()
    ]


# =====================================
# 7. RECOMMENDATION API
# =====================================

@app.post("/api/recommend")
def recommend(request: RecommendationRequest):

    isbn = str(request.isbn)
    user_input = request.user_id.strip()

    # Check selected book
    if isbn not in isbn_to_idx:

        raise HTTPException(
            status_code=404,
            detail="Book not found in recommendation model."
        )

    book_idx = isbn_to_idx[isbn]

    # Content-based similarity
    content_scores = (
        content_matrix[book_idx] @ content_matrix.T
    ).toarray().ravel()

    content_scores = normalize_scores(content_scores)

    final_scores = content_scores.copy()

    # Collaborative filtering if User ID is provided
    if user_input:

        try:
            user_id = int(user_input)

        except ValueError:

            raise HTTPException(
                status_code=400,
                detail="Please enter a valid numeric User ID."
            )

        if user_id not in user_to_idx:

            raise HTTPException(
                status_code=404,
                detail="User ID not found in training dataset."
            )

        user_idx = user_to_idx[user_id]

        cf_scores = np.asarray(
            user_features[user_idx] @ model.components_
        ).ravel()

        cf_scores = normalize_scores(cf_scores)

        # Hybrid score: 65% content + 35% collaborative
        final_scores = (
            0.65 * content_scores +
            0.35 * cf_scores
        )

        # Remove books already rated by this user
        already_rated = matrix[user_idx].indices

        final_scores[already_rated] = -1

    # Keep English books
    if "is_english" in books.columns:

        english_mask = books["is_english"].to_numpy(dtype=bool)

        final_scores[~english_mask] = -1

    # Remove selected book
    final_scores[book_idx] = -1

    # Rank books
    ranked_indices = np.argsort(final_scores)[::-1]

    results = []
    seen_titles = set()

    for idx in ranked_indices:

        if final_scores[idx] < 0:
            continue

        book = books.iloc[idx]

        title = safe_text(book["Book-Title"], "")
        normalized = normalize_title(title)

        if not normalized or normalized in seen_titles:
            continue

        seen_titles.add(normalized)

        results.append(book_details(book))

        if len(results) == 10:
            break

    return results


# =====================================
# 8. API HEALTH CHECK
# =====================================

@app.get("/api/health")
def health():

    return {
        "status": "running",
        "model": "Hybrid Book Recommendation System",
        "total_books": len(books),
        "total_users": len(user_to_idx)
    }
