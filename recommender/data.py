import pandas as pd
import re
import unicodedata
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
YEAR = r"\((\d{4})\)\s*$"

def load_letterboxd(name):
    path = next(RAW.glob(f"letterboxd-*/{name}.csv"))
    return pd.read_csv(path)

def load_movies():
    movies = pd.read_csv(f"{RAW}/ml-32m/ml-32m/movies.csv")
    year = movies["title"].str.extract(YEAR, expand=False)
    movies["year"] = pd.to_numeric(year).astype("Int64")
    movies["title"] = movies["title"].str.replace(YEAR, "", regex=True).str.strip()
    return movies

def normalize_title(title):
    # lowercase
    title = title.lower()
    # remove accents
    title = unicodedata.normalize("NFKD", title)
    title = "".join(c for c in title if not unicodedata.combining(c))
    # remove brackets at the end
    title = re.sub(r"\s*\(.*\)$", "", title)
    # move a final ", the" to the front
    for art in ["the", "a", "an", "la", "le", "les", "el"]:
        ending = ", " + art
        if title.endswith(ending):
            title = art + " " + title[:-len(ending)]
            break
    # replace punctuation with spaces
    title = re.sub(r"[^\w\s]", " ", title)
    # collapse repeated spaces
    title = " ".join(title.split())
    return title

def load_movielens_ratings():
    path = RAW / "ml-32m" / "ml-32m" / "ratings.csv"
    return pd.read_csv(path, usecols=["movieId", "rating", "userId"], dtype={"movieId": "int32", "rating": "float32", "userId": "int32"})