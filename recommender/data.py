import pandas as pd
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
YEAR = r"\((\d{4})\)\s*$"

def load_letterboxd(name):
    path = next(RAW.glob(f"letterboxd-*/{name}.csv"))
    return pd.read_csv(path)

def load_movies():
    movies = pd.read_csv(f"{RAW}/ml-latest-small/ml-latest-small/movies.csv")
    year = movies["title"].str.extract(YEAR, expand=False)
    movies["year"] = pd.to_numeric(year).astype("Int64")
    movies["title"] = movies["title"].str.replace(YEAR, "", regex=True).str.strip()
    return movies