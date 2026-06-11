# Disaster Tweet Classification

Course project for binary NLP classification on the Kaggle competition
[Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started).

The task is to predict whether a tweet describes a real disaster (`target = 1`) or not (`target = 0`).

## Project Structure

```text
configs/                 Experiment configuration
data/raw/                Kaggle files: train.csv, test.csv, sample_submission.csv
data/processed/          Local validation splits and derived files
models/                  Saved models and metrics
reports/                 LaTeX report draft
src/disaster_tweets/     Reproducible training and inference code
submissions/             Kaggle submission files
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the Kaggle dataset and put these files into `data/raw/`:

```text
train.csv
test.csv
sample_submission.csv
```

The dataset can be downloaded from the Kaggle competition page:
https://www.kaggle.com/competitions/nlp-getting-started/data

## Experiments

Create a stratified validation split:

```bash
PYTHONPATH=src python -m disaster_tweets.prepare_data --config configs/default.yaml
```

Train classical baselines:

```bash
PYTHONPATH=src python -m disaster_tweets.train_baseline --config configs/default.yaml
```

Train a transformer model:

```bash
PYTHONPATH=src python -m disaster_tweets.train_transformer --config configs/default.yaml
```

Create a Kaggle submission from the best available model:

```bash
PYTHONPATH=src python -m disaster_tweets.predict --config configs/default.yaml --model baseline
PYTHONPATH=src python -m disaster_tweets.predict --config configs/default.yaml --model transformer
PYTHONPATH=src python -m disaster_tweets.predict --config configs/default.yaml --model ensemble
```

Create a leakage-based submission from the original Figure Eight/Data For
Everyone CSV:

```bash
kaggle datasets download jannesklaas/disasters-on-social-media -p data/external --unzip
PYTHONPATH=src python -m disaster_tweets.make_leakage_submission
```

This aligns Kaggle `train + test`, sorted by `id`, with
`data/external/socialmedia-disaster-tweets-DFE.csv`. It validates the alignment
against known train labels before writing `submissions/leakage_submission.csv`.
Use this only when the experiment explicitly allows external-label leakage; it
is not a fair model-only score.

## Planned Report Claims

The report should compare:

- TF-IDF + Logistic Regression baseline.
- TF-IDF + Linear SVM baseline.
- Transformer fine-tuning with DistilBERT.
- Public Kaggle leaderboard and notebook results as previous art.

Primary metric: F1 score, matching the Kaggle competition metric.
