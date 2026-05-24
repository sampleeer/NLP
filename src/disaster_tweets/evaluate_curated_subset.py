from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import load_config, project_path
from .metrics import binary_metrics, find_best_threshold
from .text import build_text


def valid_manual_labels(labels: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(labels, errors="coerce")
    return numeric.isin([0, 1])


def ensure_clean_text(config: dict, annotations: pd.DataFrame) -> pd.DataFrame:
    if "clean_text" in annotations.columns:
        return annotations

    raw_dir = project_path(config["data"]["raw_dir"])
    train = pd.read_csv(raw_dir / config["data"]["train_file"])
    merged = annotations.merge(train, on="id", how="left", suffixes=("", "_raw"))
    feature_cfg = config["features"]
    merged["clean_text"] = [
        build_text(row, feature_cfg["use_keyword"], feature_cfg["use_location"])
        for row in merged.to_dict(orient="records")
    ]
    return merged


def evaluate_baseline(config: dict, data: pd.DataFrame, y_true: np.ndarray) -> dict:
    model_path = project_path(config["outputs"]["models_dir"], "baseline.joblib")
    meta_path = project_path(config["outputs"]["models_dir"], "baseline_meta.json")
    if not model_path.exists():
        raise FileNotFoundError(f"Baseline model not found at {model_path}")

    model = joblib.load(model_path)
    scores = model.predict_proba(data["clean_text"])[:, 1]
    if meta_path.exists():
        threshold = float(pd.read_json(meta_path, typ="series").get("threshold", 0.5))
    else:
        threshold, _ = find_best_threshold(y_true, scores)
    preds = (scores >= threshold).astype(int)
    metrics = binary_metrics(y_true, preds, scores)
    metrics["model"] = "tfidf_logreg"
    metrics["threshold"] = threshold
    return metrics


def evaluate_transformer(config: dict, data: pd.DataFrame, y_true: np.ndarray) -> dict:
    meta_path = project_path(config["outputs"]["models_dir"], "transformer_meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"Transformer metadata not found at {meta_path}")

    meta = pd.read_json(meta_path, typ="series")
    checkpoint = project_path(str(meta["checkpoint"]))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    if torch.cuda.is_available():
        model = model.cuda()

    texts = data["clean_text"].tolist()
    logits = []
    model.eval()
    batch_size = config["transformer"]["eval_batch_size"]
    max_length = config["transformer"]["max_length"]
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {name: value.cuda() for name, value in inputs.items()}
        with torch.no_grad():
            logits.append(model(**inputs).logits.detach().cpu().numpy())
    scores = np.concatenate(logits, axis=0)[:, 1]

    threshold = float(meta.get("threshold", 0.5))
    preds = (scores >= threshold).astype(int)
    metrics = binary_metrics(y_true, preds, scores)
    metrics["model"] = str(meta.get("model", config["transformer"]["model_name"]))
    metrics["threshold"] = threshold
    metrics["checkpoint"] = str(checkpoint)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--annotations", default="data/annotations/manual_review.csv")
    parser.add_argument("--output", default="reports/curated_subset_metrics.json")
    parser.add_argument("--include-transformer", action="store_true")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    annotations = pd.read_csv(project_path(args.annotations))
    annotations = ensure_clean_text(config, annotations)

    mask = valid_manual_labels(annotations["manual_label"])
    data = annotations.loc[mask].copy()
    if data.empty:
        raise ValueError("No annotated rows found. Fill manual_label with 0 or 1 first.")
    data["manual_label"] = pd.to_numeric(data["manual_label"]).astype(int)
    y_true = data["manual_label"].to_numpy()

    if len(np.unique(y_true)) < 2:
        raise ValueError("The curated subset must contain both classes to compute F1 and ROC-AUC.")

    results = []
    if "kaggle_target" in data.columns:
        kaggle_pred = pd.to_numeric(data["kaggle_target"], errors="coerce").fillna(0).astype(int).to_numpy()
        kaggle_metrics = binary_metrics(y_true, kaggle_pred, kaggle_pred)
        kaggle_metrics["model"] = "original_kaggle_label"
        results.append(kaggle_metrics)

    results.append(evaluate_baseline(config, data, y_true))
    if args.include_transformer:
        results.append(evaluate_transformer(config, data, y_true))

    summary = {
        "annotations_file": args.annotations,
        "annotated_rows": int(len(data)),
        "class_counts": data["manual_label"].value_counts().sort_index().astype(int).to_dict(),
        "results": sorted(results, key=lambda item: item["f1"], reverse=True),
    }

    output_path = project_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
