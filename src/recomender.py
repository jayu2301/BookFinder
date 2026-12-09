
import joblib
import pandas as pd
import numpy as np

# Load trained model and saved data
artifacts = joblib.load("models/book_model.pkl")

model = artifacts["model"]
user_features = artifacts["user_features"]
matrix = artifacts["matrix"]
user_to_idx = artifacts["user_to_idx"]
book_ids = artifacts["book_ids"]

# Load book details
books = pd.read_csv(
    "Dataset/cleaned_books.csv",
    dtype={"ISBN": str},
    low_memory=False
)


def recommend_books(user_id, top_n=10):

    # Check whether user exists
    if user_id not in user_to_idx:
        print("User not found in training dataset.")
        return

    # Get user's index
    user_idx = user_to_idx[user_id]

    # Calculate recommendation scores
    scores = np.asarray(
        user_features[user_idx] @ model.components_
    ).ravel().copy()

    # Remove books already rated by this user
    already_rated = matrix[user_idx].indices
    scores[already_rated] = -np.inf

    # Get top recommended book indexes
    n = min(top_n, len(scores))

    top_indices = np.argpartition(scores, -n)[-n:]
    top_indices = top_indices[
        np.argsort(scores[top_indices])[::-1]
    ]

    # Match recommended ISBNs with book details
    recommendations = []

    for idx in top_indices:
        isbn = str(book_ids[idx])

        book = books[books["ISBN"] == isbn]

        if not book.empty:
            recommendations.append({
                "Title": book.iloc[0]["Book-Title"],
                "Author": book.iloc[0]["Book-Author"],
                "Year": book.iloc[0]["Year-Of-Publication"],
                "Score": round(float(scores[idx]), 2)
            })

    # Display recommendations
    if not recommendations:
        print("No book details found.")
        return

    result = pd.DataFrame(recommendations)

    print("\nRecommended Books:\n")
    print(result.to_string(index=False))


# Test the recommender
print("Sample User IDs:", list(user_to_idx.keys())[:10])

user_id = int(input("\nEnter User ID from above: "))

recommend_books(user_id)
