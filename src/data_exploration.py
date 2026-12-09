
import pandas as pd

# ==========================
# 1. LOAD DATASETS
# ==========================

books = pd.read_csv(
    "Dataset/BX-Books.csv",
    sep=";",
    encoding="latin-1",
    on_bad_lines="skip",
    low_memory=False
)

users = pd.read_csv(
    "Dataset/BX-Users.csv",
    sep=";",
    encoding="latin-1",
    on_bad_lines="skip"
)

ratings = pd.read_csv(
    "Dataset/BX-Book-Ratings.csv",
    sep=";",
    encoding="latin-1",
    on_bad_lines="skip"
)

# ==========================
# 2. BASIC INFORMATION
# ==========================

print("\n========== DATASET SHAPES ==========")
print("Books:", books.shape)
print("Users:", users.shape)
print("Ratings:", ratings.shape)

print("\n========== BOOK COLUMNS ==========")
print(books.columns.tolist())

print("\n========== DATA TYPES ==========")
print(books.dtypes)

# ==========================
# 3. MISSING VALUES
# ==========================

print("\n========== MISSING VALUES ==========")
print("Books:\n", books.isnull().sum())
print("\nUsers:\n", users.isnull().sum())
print("\nRatings:\n", ratings.isnull().sum())

# ==========================
# 4. DUPLICATE RECORDS
# ==========================

print("\n========== DUPLICATES ==========")
print("Books:", books.duplicated().sum())
print("Users:", users.duplicated().sum())
print("Ratings:", ratings.duplicated().sum())

# ==========================
# 5. RATING ANALYSIS
# ==========================

print("\n========== RATING DISTRIBUTION ==========")
print(ratings["Book-Rating"].value_counts().sort_index())

print("\nExplicit ratings:",
      (ratings["Book-Rating"] > 0).sum())

print("Implicit ratings:",
      (ratings["Book-Rating"] == 0).sum())

# ==========================
# 6. DATA CLEANING
# ==========================

books.drop_duplicates(subset="ISBN", inplace=True)

books["Year-Of-Publication"] = pd.to_numeric(
    books["Year-Of-Publication"],
    errors="coerce"
)

books.loc[
    ~books["Year-Of-Publication"].between(1000, 2026),
    "Year-Of-Publication"
] = None

ratings.drop_duplicates(
    subset=["User-ID", "ISBN"],
    inplace=True
)

print("\n========== CLEANED DATA ==========")
print("Books:", books.shape)
print("Ratings:", ratings.shape)

# ==========================
# 7. SAVE CLEANED DATA
# ==========================

books.to_csv("Dataset/cleaned_books.csv", index=False)
ratings.to_csv("Dataset/cleaned_ratings.csv", index=False)

print("\nCleaned datasets saved successfully!")
