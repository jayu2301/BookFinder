
import joblib
import numpy as np
import pandas as pd
import re

# Load models
collab = joblib.load("models/book_model.pkl")
content = joblib.load("models/content_model.pkl")

model = collab["model"]
user_features = collab["user_features"]
matrix = collab["matrix"]
user_to_idx = collab["user_to_idx"]

books = content["books"]
book_ids = content["book_ids"]
content_matrix = content["content_matrix"]

# Create book lookup
isbn_to_idx = {
    isbn: i for i, isbn in enumerate(book_ids)
}


def normalize_title(title):
    title = str(title).lower()
    return re.sub(r"[^a-z0-9]+", "", title)


def search_books(query):

    matches = books[
        books["Book-Title"].str.contains(
            query,
            case=False,
            na=False,
            regex=False
        )
    ]

    # Prefer English results
    english_matches = matches[matches["is_english"]]

    if not english_matches.empty:
        matches = english_matches

    matches = matches.drop_duplicates(
        subset="Book-Title"
    ).head(10)

    if matches.empty:
        print("No matching book found.")
        return None

    print("\nMatching Books:\n")

    for i, (_, book) in enumerate(matches.iterrows()):
        print(
            f"{i + 1}. {book['Book-Title']} "
            f"- {book['Book-Author']}"
        )

    try:
        choice = int(input("\nSelect book number: "))

        if choice < 1 or choice > len(matches):
            print("Invalid selection.")
            return None

        return matches.iloc[choice - 1]["ISBN"]

    except ValueError:
        print("Please enter a valid number.")
        return None


def recommend_books(isbn, user_id=None, top_n=10):

    if isbn not in isbn_to_idx:
        print("Book not available.")
        return

    book_idx = isbn_to_idx[isbn]

    # Calculate content similarity
    content_scores = (
        content_matrix[book_idx] @ content_matrix.T
    ).toarray().ravel()

    # Remove non-English books
    english_mask = books["is_english"].to_numpy()
    content_scores[~english_mask] = -1

    # Remove selected book
    content_scores[book_idx] = -1

    final_scores = content_scores.copy()

    # Add collaborative filtering
    if user_id is not None and user_id in user_to_idx:

        user_idx = user_to_idx[user_id]

        cf_scores = np.asarray(
            user_features[user_idx] @ model.components_
        ).ravel()

        min_score = cf_scores.min()
        max_score = cf_scores.max()

        if max_score > min_score:
            cf_scores = (
                (cf_scores - min_score) /
                (max_score - min_score)
            )
        else:
            cf_scores = np.zeros_like(cf_scores)

        final_scores = (
            0.65 * content_scores +
            0.35 * cf_scores
        )

        # Exclude books already rated by user
        already_rated = matrix[user_idx].indices
        final_scores[already_rated] = -1

        # Exclude selected book
        final_scores[book_idx] = -1

    elif user_id is not None:
        print("User not found. Showing content-based results.")

    # Rank books
    ranked_indices = np.argsort(final_scores)[::-1]

    results = []
    seen_titles = set()

    for idx in ranked_indices:

        if final_scores[idx] < 0:
            continue

        book = books.iloc[idx]

        title = book["Book-Title"]
        normalized = normalize_title(title)

        # Skip duplicate titles
        if not normalized or normalized in seen_titles:
            continue

        seen_titles.add(normalized)

        results.append({
            "Title": title,
            "Author": book["Book-Author"],
            "Year": book["Year-Of-Publication"],
            "Score": round(float(final_scores[idx]), 3)
        })

        if len(results) == top_n:
            break

    if not results:
        print("No recommendations found.")
        return

    print("\nRecommended Books:\n")

    print(pd.DataFrame(results).to_string(index=False))


# Main testing program
print("\n==============================")
print("       BOOK FINDER")
print("==============================")

query = input("\nEnter a book name: ")

selected_isbn = search_books(query)

if selected_isbn:

    user_input = input(
        "\nEnter User ID for personalized results "
        "(press Enter to skip): "
    ).strip()

    if user_input:
        try:
            user_id = int(user_input)
        except ValueError:
            print("Invalid User ID. Using content-based results.")
            user_id = None
    else:
        user_id = None

    recommend_books(selected_isbn, user_id)
