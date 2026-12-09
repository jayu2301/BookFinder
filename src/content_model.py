
import pandas as pd
import joblib
import re

from langdetect import detect, DetectorFactory, LangDetectException
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

DetectorFactory.seed = 0

# Load collaborative model
collab = joblib.load("models/book_model.pkl")

# Load books
books = pd.read_csv(
    "Dataset/cleaned_books.csv",
    dtype={"ISBN": str},
    low_memory=False
)

# Keep exactly the same ISBN order as collaborative model
book_ids = [str(isbn) for isbn in collab["book_ids"]]

books = books.drop_duplicates(subset="ISBN")
books = books.set_index("ISBN")
books = books.reindex(book_ids)
books.index.name = "ISBN"

# Fill missing values
for col in ["Book-Title", "Book-Author", "Publisher"]:
    books[col] = books[col].fillna("").astype(str)

# Detect language from title
def is_english(title):

    title = str(title).strip()

    # Avoid unreliable detection on very short titles
    if len(title.split()) < 3:
        return True

    try:
        return detect(title) == "en"

    except LangDetectException:
        return True


books["is_english"] = books["Book-Title"].apply(is_english)

# Prepare separate text features
title_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)

author_vectorizer = TfidfVectorizer(
    stop_words="english",
    min_df=2
)

publisher_vectorizer = TfidfVectorizer(
    stop_words="english",
    min_df=2
)

title_features = title_vectorizer.fit_transform(
    books["Book-Title"]
)

author_features = author_vectorizer.fit_transform(
    books["Book-Author"]
)

publisher_features = publisher_vectorizer.fit_transform(
    books["Publisher"]
)

# Give more importance to book titles
content_matrix = hstack([
    title_features * 3.0,
    author_features * 0.5,
    publisher_features * 0.2
]).tocsr()

# Save everything
artifacts = {
    "content_matrix": content_matrix,
    "books": books.reset_index(),
    "book_ids": book_ids
}

joblib.dump(artifacts, "models/content_model.pkl")

print("\nContent-Based Model trained successfully!")
print("Total books:", len(books))
print("English books:", books["is_english"].sum())
print("Other/uncertain language books:", (~books["is_english"]).sum())
print("Feature matrix:", content_matrix.shape)
