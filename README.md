# Movie recommender

A machine learning project that recommends films based on your Letterboxd ratings and the [MovieLens](https://grouplens.org/datasets/movielens/) dataset.

I'm building it to learn how recommender systems work, to understand the foundations of machine learning better, and because I want good movie recommendations.

## Status

- [x] Load the data
- [ ] Match Letterboxd films to MovieLens (in progress)
- [ ] Baseline: each film's average rating
- [ ] Content model: ridge regression on genres
- [ ] Collaborative filtering: matrix factorization from scratch in NumPy
- [ ] Compare the models and recommend films
- [ ] Stretch goal: a small neural network recommender

## What I've found so far

- **I rate older films higher.** Films released up to 2018 average 4.07 stars (44 films), and newer ones average 3.19 (54 films). This probably says more about how I choose films than about their age: I pick older films myself, while I often watch newer ones because they just came out or someone else wanted to see them.
- **This could mislead a model.** It might learn that "newer means worse", when the real reason is that I didn't choose the film.
- **The dataset's size matters.** The small MovieLens dataset only matched 37 of my 98 ratings, partly because it stops in 2018, so I'm moving to the 32M version.

## Setup

Instructions are for Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The data isn't included in this repo. To run the project:

1. Export your Letterboxd data (Settings → Data → Export your data) and extract it into `data/raw/`, keeping the `letterboxd-...` folder name.
2. Download [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) and extract it into `data/raw/`.

Then open the notebooks in `notebooks/` using the `.venv` kernel.

## Data

This project uses MovieLens data from GroupLens, for non-commercial purposes:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872