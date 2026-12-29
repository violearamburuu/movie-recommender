# Movie recommender

A machine learning project that recommends films to me, based on my Letterboxd ratings and the [MovieLens](https://grouplens.org/datasets/movielens/) dataset.

I'm building it to learn how recommender systems work, to understand the foundations of machine learning better, and because I want good movie recommendations.

## Status

- [x] Load the data
- [x] Match Letterboxd films to MovieLens
- [x] Baseline: each film's average rating
- [x] Content model: ridge regression on genres
- [x] Collaborative filtering: matrix factorization from scratch in NumPy
- [x] Compare the models and recommend films
- [x] Stretch goal: semantic matching with text embeddings of MovieLens tags
- [x] Stretch goal: a small neural network recommender in PyTorch

## What I've found so far

- **I rate older films higher.** Films released up to 2018 average 4.07 stars (44 films), and newer ones average 3.19 (54 films). This probably says more about how I choose films than about their age: I pick older films myself, while I often watch newer ones because they just came out or someone else wanted to see them.
- **This could mislead a model.** It might learn that "newer means worse", when the real reason is that I didn't choose the film.
- **The dataset's size matters.** Moving from the small MovieLens dataset to the 32M version raised my matched ratings from 37 to 52 of 98. Fixing four more by hand brought it to 56.
- **Genres alone aren't enough.** A model that only knows genres did worse than the film's average, because it can't tell a good film from a bad one. Starting from the average and learning how I differ from it worked best.
- **Much of that improvement is simple.** Most of it comes from learning that I rate these films higher than the average user, and genres add a smaller part.
- **Other people's ratings can replace genres.** Matrix factorization learned 20 traits for each film from 3.1 million ratings, only from who liked what. Those traits predicted my ratings at least as well as genres did.
- **A more modern technique didn't win.** I turned each film's tags into embeddings with a pre-trained text model, but they added almost nothing. Each film gets 384 numbers, which is too many to learn from with only 56 ratings.
- **The neural network didn't win either.** With the same data and training, matrix factorization predicted other people's ratings better than a small neural network. Its simple formula already fits the problem, while the network has to discover one.
- **The recommendations favour famous films.** This is called popularity bias, and it happens partly because every prediction starts from the film's average. I tried leaving out the most rated films, but a popular film can still be a good match for me, so I kept them.

## Results

Mean absolute error (MAE) is how many stars off the predictions are on average, so lower is better. Measured on my 56 matched ratings, using 5-fold cross-validation for the models that learn from them.

| Model | MAE |
|---|---|
| Film average (baseline) | 1.05 |
| Ridge on genres | 1.10 |
| Film average + ridge on tag embeddings | 0.93 |
| Film average + ridge on genres | 0.88 |
| Film average + ridge on learned traits (matrix factorization) | **0.85** |

The last two clearly beat the baseline, but the difference between them is too small to be sure which is better with only 56 ratings. The learned traits won in 4 of the 5 folds. The tag embeddings beat the baseline too, but only because the model learns that I rate these films higher than average. The last three results are slightly optimistic, because I chose the ridge penalty using the same folds.

### Matrix factorization or a neural network?

I also rebuilt matrix factorization in PyTorch and compared it with a small neural network, both trained for 10 epochs. The first column is measured on 100,000 MovieLens ratings that the models never saw, and the second on my own.

| Model | MAE on MovieLens | MAE on my ratings |
|---|---|---|
| Matrix factorization in NumPy | 0.602 | **0.85** |
| Matrix factorization in PyTorch | **0.585** | 0.90 |
| Neural network | 0.600 | 0.87 |

The two columns can't be compared with each other. They also disagree about which model is best, and I trust the first one more: with only 56 ratings of mine, differences this small can be luck.

## Recommendations

The top 5 of each list, from the NumPy matrix factorization:

| | From my watchlist | New films |
|---|---|---|
| 1 | Pulp Fiction | Back to the Future |
| 2 | Twin Peaks | David Attenborough: A Life on Our Planet |
| 3 | The Hunt | Forrest Gump |
| 4 | All Watched Over by Machines of Loving Grace | The Lord of the Rings: The Two Towers |
| 5 | Oldboy | The Lord of the Rings: The Fellowship of the Ring |

There are longer lists at the end of `notebooks/03_collaborative.ipynb`.

**In conclusion:** I need to watch more movies (and actually rate them).

## How to read this project

You don't need to install anything: the notebooks include their results and can be read here on GitHub, in order.

1. [Explore and match](notebooks/01_explore_and_match.ipynb): my ratings, and finding my films in MovieLens
2. [Baseline and content model](notebooks/02_baseline_and_content.ipynb): film averages and genres
3. [Matrix factorization](notebooks/03_collaborative.ipynb): built from scratch in NumPy, and the recommendations
4. [Tags](notebooks/04_tags.ipynb): text embeddings of film tags
5. [Neural network](notebooks/05_neural_network.ipynb): PyTorch, compared with matrix factorization

## Running it yourself

This is a learning project built around my own ratings, not a ready-made app. You can run it with your own Letterboxd data, but expect to adapt some cells, and the explanations will still be about my results.

1. Install the dependencies (Windows PowerShell):

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Export your Letterboxd data (Settings → Data → Export your data) and extract it into `data/raw/`, keeping the `letterboxd-...` folder name.
3. Download [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) and extract it into `data/raw/ml-32m/`, so that `movies.csv` ends up in `data/raw/ml-32m/ml-32m/`.
4. Create an empty `data/processed/` folder.
5. Run the notebooks in order. The first one creates the files that the others need.

What you'll probably need to adapt:

- **Films that don't match:** the `manual` and `manual_watchlist` lists in notebook 1 are for my films.
- **Genres:** notebook 2 removes the `IMAX` and `(no genres listed)` columns, which gives an error if none of your films have them.

### Tests

The tests check how film titles are cleaned up before matching. They don't need any of the data:

```powershell
.venv\Scripts\python -m pytest
```

## Data

This project uses MovieLens data from GroupLens, for non-commercial purposes:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
