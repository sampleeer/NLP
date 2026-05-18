# Five-Day Project Plan

## Topic

Disaster-related tweet classification using classical NLP baselines and transformer-based fine-tuning.

## Main Dataset

Kaggle competition: Natural Language Processing with Disaster Tweets.

- Task: binary classification of tweets.
- Input: tweet text, optional keyword, optional location.
- Target: `1` if the tweet is about a real disaster, otherwise `0`.
- Metric: F1 score.
- Train size: 7,613 labeled tweets.
- Test size: 3,263 unlabeled tweets.

## Previous Art to Cite

Use these sources in Related Work and Results:

- Kaggle competition page and public leaderboard.
- Public Kaggle notebooks for TF-IDF/logistic regression, BERT, DistilBERT, and ensemble solutions.
- BERT: Devlin et al., 2019.
- DistilBERT: Sanh et al., 2019.
- If needed, a paper using the same dataset for disaster tweet classification.

## Experiments

1. Prepare stratified 80/20 validation split.
2. Train TF-IDF + Logistic Regression.
3. Train TF-IDF + Linear SVM.
4. Fine-tune DistilBERT.
5. Submit best model to Kaggle and record public score.
6. Compare validation and Kaggle scores with public leaderboard / public notebooks.

## Strong Result Strategy

To make the project more competitive without overcomplicating it:

- Use keyword as a prefix to the tweet text.
- Tune logistic regression regularization.
- Tune transformer threshold on validation F1 instead of always using argmax.
- Try `roberta-base` or `microsoft/deberta-v3-small` if DistilBERT is not strong enough and compute allows it.
- Optionally ensemble transformer and TF-IDF model by averaging probabilities.

## Report Checklist

- Abstract: task, dataset, best method, repository link.
- Introduction: why disaster tweet filtering matters.
- Related Work: Kaggle previous art + BERT/DistilBERT + classical baselines.
- Model Description: preprocessing, TF-IDF baselines, transformer fine-tuning.
- Dataset: columns, size, split, license/access note.
- Experiments: metrics, setup, hyperparameters, baselines.
- Results: validation table, Kaggle score, error analysis examples.
- Conclusion: what was implemented and best achieved result.

