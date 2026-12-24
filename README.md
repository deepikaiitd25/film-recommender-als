# Recommending films by solving ridge problems

MTL103 / MTL2003 Winter Project 12 (matrix factorisation), IIT Delhi.

Most viewers have rated only a few films, so a viewer x film ratings table is mostly empty. This project predicts the missing ratings by giving every viewer and every film a short vector of numbers, and fitting those vectors with alternating ridge regressions (ALS).

## The model

- Viewer `u` has a vector `p_u` with `d` numbers. Film `i` has a vector `q_i` with `d` numbers.
- The predicted rating is the dot product `p_u . q_i`.
- With `Omega` the set of known (viewer, film) pairs, we minimise

```
sum over (u,i) in Omega of (r_ui - p_u . q_i)^2  +  lambda * ( sum_u |p_u|^2 + sum_i |q_i|^2 )
```

- If the film vectors are frozen, each viewer's best vector is a ridge regression. If the viewer vectors are frozen, each film's best vector is a ridge regression.
- ALS alternates the two exact updates. Each half-sweep solves its part exactly, so the objective can never increase.

For one viewer, with the frozen vectors of the films they rated stacked as the rows of `Q` and their ratings in `r`, the update solves

```
(Q^T Q + lambda I) p = Q^T r
```

## Step 1: toy table

A 4 viewers x 5 films table with 7 empty cells (`-` means not rated). It is stored in `data/toy_ratings.csv`.

| | Film 0 | Film 1 | Film 2 | Film 3 | Film 4 |
|---|---|---|---|---|---|
| **Viewer 0** | 5 | 3 | - | 1 | - |
| **Viewer 1** | 4 | - | - | 1 | 2 |
| **Viewer 2** | 1 | 1 | - | 5 | 4 |
| **Viewer 3** | - | 1 | 5 | 4 | - |

Settings: `d = 2`, `lambda = 0.1`, 40 sweeps, small random start (seed 0).

What the script checks:

1. **Hand update.** One viewer, film factors 1 and 2, ratings 3 and 5, `lambda = 1`. Minimising `(3-p)^2 + (5-2p)^2 + p^2` gives `p = 13/6`. The code reproduces this value.
2. **Objective never increases.** The objective is recorded at the start and after each half of each sweep (81 values), and the script stops with an error if any value goes up. Error is summed only over observed ratings.

## How to run

```
pip install numpy matplotlib
python code/step1.py
```

The script prints the hand check, the objective at the start and end, real versus predicted ratings, and guesses for the empty cells. It saves the plot to `figures/objective_vs_sweep.png`.

## Step 2: MovieLens data, validation split and baseline

**Goal:** get the real data ready and set a score to beat, before training any model.

### Data
MovieLens 100K: 943 viewers, 1682 films, 100,000 ratings from 1 to 5.
Download `ml-100k.zip` from grouplens.org and unzip it inside `data/`, so the files are at `data/ml-100k/u1.base` and `data/ml-100k/u1.test`. The folder is in `.gitignore`, so it is not uploaded.

| File | Ratings | Use |
|---|---|---|
| `u1.base` | 80,000 | training and validation |
| `u1.test` | 20,000 | only for the final score |

Ids in the files start at 1. The code subtracts 1, so viewers are 0 to 942 and films are 0 to 1681.

### Validation split
`u1.base` is shuffled with a fixed seed (0) and cut into:
- **72,000** training ratings
- **8,000** validation ratings, used later to choose d and the penalty

The test file is not touched until the end.

### Baseline: film mean
For each film, predict the average of its training ratings. Films with no training rating get the overall training mean (3.528).

| Predictor | Validation RMSE |
|---|---|
| Overall mean for everything | 1.1296 |
| Film mean (the baseline) | 1.0293 |

Test RMSE (means from all of `u1.base`): overall mean = ____ , film mean = ____

The film-mean baseline is the score the ALS model has to beat in Step 3.

### Fallback rule
A model can only predict for a viewer and film it has learned. The rule is:
- If the viewer or the film has no training rating, predict the film's mean (the overall mean if the film has none either).
- Otherwise predict the dot product p·q, clipped to the range 1 to 5.

In the training part, 53 films and 0 viewers have no rating. The rule is checked on small made-up vectors, and all four checks pass.

### Run
```
python code/step2.py
```
