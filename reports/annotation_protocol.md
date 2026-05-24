# Manual Annotation Protocol

## Goal

Build a curated evaluation subset for the Disaster Tweets task. This subset is used only for analysis and model comparison, not for training the final Kaggle submission.

## Label Definition

- `1`: the tweet reports, describes, warns about, or directly references a real disaster, emergency, accident, violent event, evacuation, wildfire, flood, explosion, injury, death, or similar real-world harmful event.
- `0`: the tweet uses disaster-related language metaphorically, jokingly, in entertainment/sports/music contexts, as an idiom, or without evidence of a real emergency.

## Annotation Rules

1. Label only from the visible tweet text, keyword, and location fields.
2. Do not use hidden Kaggle test labels or leaderboard feedback.
3. Use `confidence = high` when the label is clear from the text.
4. Use `confidence = medium` when the label is likely but depends on context.
5. Use `confidence = low` when the example is ambiguous; add a short note in `annotation_note`.
6. Keep the original Kaggle label in `kaggle_target`; write the new label only in `manual_label`.

## Workflow

Generate candidates:

```bash
PYTHONPATH=src python -m disaster_tweets.create_annotation_set --sample-size 500
```

Fill `data/annotations/manual_review.csv`:

- `manual_label`: `0` or `1`
- `confidence`: `high`, `medium`, or `low`
- `annotation_note`: optional short explanation

Evaluate models on the curated subset:

```bash
PYTHONPATH=src python -m disaster_tweets.evaluate_curated_subset
```

Optionally include the saved transformer checkpoint:

```bash
PYTHONPATH=src python -m disaster_tweets.evaluate_curated_subset --include-transformer
```
