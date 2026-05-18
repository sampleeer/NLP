from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .config import load_config, project_path
from .metrics import binary_metrics, find_best_threshold


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    set_seed(config["seed"])

    processed_dir = project_path(config["data"]["processed_dir"])
    models_dir = project_path(config["outputs"]["models_dir"])
    output_dir = models_dir / "distilbert"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_dir / "train_split.csv")
    valid_df = pd.read_csv(processed_dir / "valid_split.csv")
    target_column = config["features"]["target_column"]

    model_name = config["transformer"]["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["clean_text"], truncation=True, max_length=config["transformer"]["max_length"])

    train_ds = Dataset.from_pandas(train_df[["clean_text", target_column]].rename(columns={target_column: "labels"}))
    valid_ds = Dataset.from_pandas(valid_df[["clean_text", target_column]].rename(columns={target_column: "labels"}))
    train_ds = train_ds.map(tokenize, batched=True)
    valid_ds = valid_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1": f1_score(labels, preds)}

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=config["transformer"]["learning_rate"],
        per_device_train_batch_size=config["transformer"]["train_batch_size"],
        per_device_eval_batch_size=config["transformer"]["eval_batch_size"],
        num_train_epochs=config["transformer"]["num_train_epochs"],
        weight_decay=config["transformer"]["weight_decay"],
        warmup_ratio=config["transformer"]["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    predictions = trainer.predict(valid_ds)
    scores = predictions.predictions[:, 1]
    threshold, tuned_f1 = find_best_threshold(valid_df[target_column], scores)
    preds = (scores >= threshold).astype(int)
    metrics = binary_metrics(valid_df[target_column], preds, scores)
    metrics["model"] = model_name
    metrics["threshold"] = threshold
    metrics["tuned_f1"] = tuned_f1

    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))
    with (models_dir / "transformer_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with (models_dir / "transformer_meta.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
