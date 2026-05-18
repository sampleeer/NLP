from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import load_config, project_path
from .metrics import binary_metrics, find_best_threshold


def predict_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int) -> np.ndarray:
    logits = []
    model.eval()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            logits.append(model(**inputs).logits.cpu().numpy())
    return np.concatenate(logits, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    checkpoint = project_path(args.checkpoint)
    models_dir = project_path(config["outputs"]["models_dir"])
    best_dir = models_dir / "distilbert" / "best"

    valid = pd.read_csv(project_path(config["data"]["processed_dir"], "valid_split.csv"))
    target_column = config["features"]["target_column"]

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    logits = predict_logits(
        model,
        tokenizer,
        valid["clean_text"].tolist(),
        config["transformer"]["max_length"],
        config["transformer"]["eval_batch_size"],
    )
    scores = logits[:, 1]
    threshold, tuned_f1 = find_best_threshold(valid[target_column], scores, start=float(scores.min()), stop=float(scores.max()))
    preds = (scores >= threshold).astype(int)
    metrics = binary_metrics(valid[target_column], preds, scores)
    metrics["model"] = config["transformer"]["model_name"]
    metrics["checkpoint"] = str(checkpoint)
    metrics["threshold"] = threshold
    metrics["tuned_f1"] = tuned_f1

    if best_dir.exists():
        shutil.rmtree(best_dir)
    shutil.copytree(checkpoint, best_dir)
    with (models_dir / "transformer_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with (models_dir / "transformer_meta.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

