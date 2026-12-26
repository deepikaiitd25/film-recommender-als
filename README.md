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
## Step 3: Choosing d and the penalty, then testing

**Goal:** train the ALS model on the real MovieLens data, choose d and the penalty on validation only, and then report the test score against the film-mean baseline.

### How d and the penalty were chosen (`code/step3.py`)
Each setting was trained on the 72,000 training ratings for 20 sweeps and scored on the 8,000 validation ratings. The test file was not used. Smaller RMSE is better. The film-mean baseline on validation is 1.0293.

| penalty | d=2 | d=5 | d=10 |
|---|---|---|---|
| 0.1 | 0.9469 | 1.0115 | 1.1125 |
| 0.3 | 0.9409 | 0.9934 | 1.0766 |
| 1 | 0.9353 | 0.9739 | 1.0290 |
| 2 | **0.9334** | 0.9568 | 0.9876 |
| 5 | 0.9458 | **0.9463** | **0.9669** |
| 10 | 0.9786 | 0.9673 | 0.9738 |
| 20 | 1.0577 | 1.0476 | 1.0456 |
| 40 | 1.2306 | 1.2297 | 1.2298 |

What the table shows:
- **A penalty that is too small overfits.** The model memorises the training ratings, and this hurts most for large d, which has the most numbers to fit.
- **A penalty that is too large underfits.** It shrinks all the vectors, and so all the predictions, toward 0. The model has no average-rating term, so penalties of 20 and 40 end up worse than the baseline.
- **With 72,000 ratings, a small d does best.** Bigger d needs a bigger penalty and still does not catch up.
- **Chosen:** d=2 with penalty 2 (validation RMSE 0.9334). For each d, the best penalty lies inside the grid, not on its edge.
- In every run the objective never increased after either half-sweep (checked by an assert).

### Test results (`code/step3_test.py`)
The model was retrained on all 80,000 ratings of `u1.base`, with the best penalty for each d, and scored once on `u1.test` (20,000 ratings).

Film-mean baseline, test RMSE: **1.0334**

| d | penalty | test RMSE |
|---|---|---|
| 2 | 2 | **0.9353** |
| 5 | 5 | 0.9531 |
| 10 | 5 | 0.9659 |

The test score of d=2 (0.9353) is close to its validation score (0.9334), so choosing the settings on validation did not overfit.

### Frequent vs infrequent films
Test RMSE, split by how many training ratings the film has:

| films with | test ratings | baseline | d=2 | d=5 | d=10 |
|---|---|---|---|---|---|
| no training ratings | 32 | 1.9064 | 1.9064 | 1.9064 | 1.9064 |
| 1 to 20 ratings | 1565 | 1.2314 | **1.0519** | 1.1948 | 1.1820 |
| more than 20 ratings | 18403 | 1.0126 | **0.9221** | 0.9271 | 0.9428 |

- **Films with many ratings:** ALS beats the baseline for every d (about 0.09 better for d=2).
- **Films with few ratings:** the film mean is noisy, so the baseline is worst here. d=2 improves it a lot (1.2314 to 1.0519). d=5 and d=10 help only a little, because a film vector with 5 or 10 numbers overfits when the film has only a few ratings.
- **Films with no training ratings:** the fallback rule gives every model the overall mean, so all columns are equal. There are only 32 such test ratings.
- d=2 is best in every group, so no group benefits from a larger d on this data.

### Run
```
python code/step3.py
python code/step3_test.py
```
