
import pandas as pd
import numpy as np
import joblib

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

# 1. Load cleaned ratings
ratings = pd.read_csv("Dataset/cleaned_ratings.csv")

# 2. Remove unrated books
ratings = ratings[ratings["Book-Rating"] > 0].copy()

# 3. Keep users with at least 5 ratings
user_counts = ratings["User-ID"].value_counts()
ratings = ratings[
    ratings["User-ID"].isin(user_counts[user_counts >= 5].index)
]

# 4. Keep books with at least 5 ratings
book_counts = ratings["ISBN"].value_counts()
ratings = ratings[
    ratings["ISBN"].isin(book_counts[book_counts >= 5].index)
]

print("Filtered ratings:", ratings.shape)

# 5. Create user and book mappings
user_ids = ratings["User-ID"].unique()
book_ids = ratings["ISBN"].unique()

user_to_idx = {user: i for i, user in enumerate(user_ids)}
book_to_idx = {book: i for i, book in enumerate(book_ids)}

# 6. Create sparse user-book matrix
rows = ratings["User-ID"].map(user_to_idx)
cols = ratings["ISBN"].map(book_to_idx)

matrix = csr_matrix(
    (
        ratings["Book-Rating"].values,
        (rows, cols)
    ),
    shape=(len(user_ids), len(book_ids))
)

print("User-book matrix:", matrix.shape)

# 7. Train ML model
model = TruncatedSVD(
    n_components=50,
    random_state=42
)

user_features = model.fit_transform(matrix)

print("Model training completed!")
print("Explained variance:", model.explained_variance_ratio_.sum())

# 8. Save trained model
artifacts = {
    "model": model,
    "user_features": user_features,
    "matrix": matrix,
    "user_to_idx": user_to_idx,
    "book_to_idx": book_to_idx,
    "book_ids": book_ids
}

joblib.dump(artifacts, "models/book_model.pkl")

print("Model saved successfully!")
