from __future__ import annotations

import argparse
import json

import pandas as pd

from .config import load_config, project_path
from .text import clean_text


def text_stats(frame: pd.DataFrame) -> dict:
    lengths = frame["text"].astype(str).str.len()
    tokens = frame["text"].astype(str).str.split().map(len)
    return {
        "rows": int(len(frame)),
        "mean_chars": float(lengths.mean()),
        "median_chars": float(lengths.median()),
        "mean_tokens": float(tokens.mean()),
        "median_tokens": float(tokens.median()),
    }


def top_keywords(frame: pd.DataFrame, n: int = 15) -> list[dict]:
    keyword_frame = frame.dropna(subset=["keyword"]).copy()
    grouped = keyword_frame.groupby("keyword")["target"].agg(["count", "mean"]).sort_values("count", ascending=False)
    return [
        {"keyword": str(idx), "count": int(row["count"]), "positive_rate": float(row["mean"])}
        for idx, row in grouped.head(n).iterrows()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    train = pd.read_csv(project_path(config["data"]["raw_dir"], config["data"]["train_file"]))
    test = pd.read_csv(project_path(config["data"]["raw_dir"], config["data"]["test_file"]))
    train["clean_text"] = train["text"].map(clean_text)
    test["clean_text"] = test["text"].map(clean_text)

    result = {
        "train": text_stats(train),
        "test": text_stats(test),
        "class_distribution": {
            str(label): int(count) for label, count in train["target"].value_counts().sort_index().items()
        },
        "class_rate": {
            str(label): float(count / len(train)) for label, count in train["target"].value_counts().sort_index().items()
        },
        "missing_keyword_rate_train": float(train["keyword"].isna().mean()),
        "missing_location_rate_train": float(train["location"].isna().mean()),
        "top_keywords": top_keywords(train),
    }
    output_path = project_path("reports", "eda_summary.json")
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

