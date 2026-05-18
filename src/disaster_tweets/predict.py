from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from .config import load_config, project_path
from .text import build_text


def predict_baseline(config: dict, test: pd.DataFrame) -> np.ndarray:
    models_dir = project_path(config["outputs"]["models_dir"])
    model = joblib.load(models_dir / "baseline.joblib")
    meta_path = models_dir / "baseline_meta.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as file:
            meta = json.load(file)
        threshold = meta.get("threshold", 0.5)
        if hasattr(model.named_steps["clf"], "predict_proba"):
            scores = model.predict_proba(test["clean_text"])[:, 1]
        else:
            scores = model.decision_function(test["clean_text"])
        return (scores >= threshold).astype(int)
    return model.predict(test["clean_text"])


def predict_transformer(config: dict, test: pd.DataFrame) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    models_dir = project_path(config["outputs"]["models_dir"])
    model_dir = models_dir / "distilbert" / "best"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    threshold = 0.0
    meta_path = models_dir / "transformer_meta.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as file:
            threshold = json.load(file).get("threshold", threshold)

    predictions = []
    max_length = config["transformer"]["max_length"]
    batch_size = config["transformer"]["eval_batch_size"]
    for start in range(0, len(test), batch_size):
        texts = test["clean_text"].iloc[start : start + batch_size].tolist()
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        predictions.extend((logits[:, 1] >= threshold).int().cpu().numpy().tolist())
    return np.array(predictions)


def predict_ensemble(config: dict, test: pd.DataFrame) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    models_dir = project_path(config["outputs"]["models_dir"])
    baseline = joblib.load(models_dir / "baseline.joblib")
    if hasattr(baseline.named_steps["clf"], "predict_proba"):
        baseline_scores = baseline.predict_proba(test["clean_text"])[:, 1]
    else:
        raw_scores = baseline.decision_function(test["clean_text"])
        baseline_scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())

    model_dir = models_dir / "distilbert" / "best"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    transformer_scores = []
    max_length = config["transformer"]["max_length"]
    batch_size = config["transformer"]["eval_batch_size"]
    for start in range(0, len(test), batch_size):
        texts = test["clean_text"].iloc[start : start + batch_size].tolist()
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
        transformer_scores.extend(probs.cpu().numpy().tolist())

    alpha = 0.8
    threshold = 0.6
    scores = alpha * np.array(transformer_scores) + (1 - alpha) * baseline_scores
    return (scores >= threshold).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", choices=["baseline", "transformer", "ensemble"], default="baseline")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    raw_dir = project_path(config["data"]["raw_dir"])
    submissions_dir = project_path(config["outputs"]["submissions_dir"])
    submissions_dir.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(raw_dir / config["data"]["test_file"])
    feature_cfg = config["features"]
    test["clean_text"] = [
        build_text(row, feature_cfg["use_keyword"], feature_cfg["use_location"])
        for row in test.to_dict(orient="records")
    ]

    if args.model == "baseline":
        preds = predict_baseline(config, test)
    elif args.model == "transformer":
        preds = predict_transformer(config, test)
    else:
        preds = predict_ensemble(config, test)

    submission = pd.DataFrame({"id": test["id"], "target": preds.astype(int)})
    output_path = submissions_dir / f"{args.model}_submission.csv"
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}")


if __name__ == "__main__":
    main()
