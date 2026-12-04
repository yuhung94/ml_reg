# NTU ML Learning Tech Regression Game

Kaggle competition: https://www.kaggle.com/competitions/ntu-115-1-ml-learning-tech-reg-game

## Setup

```bash
source ~/myenv/bin/activate
```

## Structure

- `data/raw/`: downloaded competition data (`train.csv`, `test.csv`, and `sample_submission.csv`); ignored by Git.
- `notebooks/`: exploratory analysis and experiments.
- `src/`: reusable training and prediction code.
- `submissions/`: generated submission files; ignored by Git.

To download the data again:

```bash
kaggle competitions download -c ntu-115-1-ml-learning-tech-reg-game
unzip -n ntu-115-1-ml-learning-tech-reg-game.zip -d data/raw
```
