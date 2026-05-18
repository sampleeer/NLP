from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import load_config, project_path
from .metrics import binary_metrics


def train_logreg(config: dict, train: pd.DataFrame, valid: pd.DataFrame) -> tuple[Pipeline, dict]:
    target_column = config["features"]["target_column"]
    best_model = None
    best_metrics = None

    for c_value in config["baseline"]["c_values"]:
        model = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=config["baseline"]["max_features"],
                        ngram_range=tuple(config["baseline"]["ngram_range"]),
                        min_df=config["baseline"]["min_df"],
                        sublinear_tf=True,
                    ),
                ),
                ("clf", LogisticRegression(C=c_value, max_iter=2000, solver="liblinear", random_state=config["seed"])),
            ]
        )
        model.fit(train["clean_text"], train[target_column])
        scores = model.predict_proba(valid["clean_text"])[:, 1]
        preds = (scores >= 0.5).astype(int)
        metrics = binary_metrics(valid[target_column], preds, scores)
        metrics["model"] = "tfidf_logreg"
        metrics["C"] = c_value
        if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
            best_model = model
            best_metrics = metrics

    assert best_model is not None and best_metrics is not None
    return best_model, best_metrics


def train_linear_svm(config: dict, train: pd.DataFrame, valid: pd.DataFrame) -> tuple[Pipeline, dict]:
    target_column = config["features"]["target_column"]
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=config["baseline"]["max_features"],
                    ngram_range=tuple(config["baseline"]["ngram_range"]),
                    min_df=config["baseline"]["min_df"],
                    sublinear_tf=True,
                ),
            ),
            ("clf", LinearSVC(C=1.0, random_state=config["seed"])),
        ]
    )
    model.fit(train["clean_text"], train[target_column])
    scores = model.decision_function(valid["clean_text"])
    preds = model.predict(valid["clean_text"])
    metrics = binary_metrics(valid[target_column], preds, scores)
    metrics["model"] = "tfidf_linear_svm"
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    processed_dir = project_path(config["data"]["processed_dir"])
    models_dir = project_path(config["outputs"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / "train_split.csv")
    valid = pd.read_csv(processed_dir / "valid_split.csv")

    logreg_model, logreg_metrics = train_logreg(config, train, valid)
    svm_model, svm_metrics = train_linear_svm(config, train, valid)
    results = sorted([logreg_metrics, svm_metrics], key=lambda item: item["f1"], reverse=True)

    best_model = logreg_model if results[0]["model"] == "tfidf_logreg" else svm_model
    joblib.dump(best_model, models_dir / "baseline.joblib")

    with (models_dir / "baseline_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

