from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import load_config, project_path
from .text import build_text


def predict_baseline(config: dict, test: pd.DataFrame) -> np.ndarray:
    model = joblib.load(project_path(config["outputs"]["models_dir"], "baseline.joblib"))
    return model.predict(test["clean_text"])


def predict_transformer(config: dict, test: pd.DataFrame) -> np.ndarray:
    model_dir = project_path(config["outputs"]["models_dir"], "distilbert", "best")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    predictions = []
    max_length = config["transformer"]["max_length"]
    batch_size = config["transformer"]["eval_batch_size"]
    for start in range(0, len(test), batch_size):
        texts = test["clean_text"].iloc[start : start + batch_size].tolist()
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        predictions.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
    return np.array(predictions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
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
    else:
        preds = predict_transformer(config, test)

    submission = pd.DataFrame({"id": test["id"], "target": preds.astype(int)})
    output_path = submissions_dir / f"{args.model}_submission.csv"
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}")


if __name__ == "__main__":
    main()

