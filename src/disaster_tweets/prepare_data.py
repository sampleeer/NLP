from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_config, project_path
from .text import build_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    raw_dir = project_path(config["data"]["raw_dir"])
    processed_dir = project_path(config["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_path = raw_dir / config["data"]["train_file"]
    if not train_path.exists():
        raise FileNotFoundError(f"Expected Kaggle train file at {train_path}")

    train = pd.read_csv(train_path)
    feature_cfg = config["features"]
    train["clean_text"] = [
        build_text(row, feature_cfg["use_keyword"], feature_cfg["use_location"])
        for row in train.to_dict(orient="records")
    ]

    train_split, valid_split = train_test_split(
        train,
        test_size=config["data"]["valid_size"],
        stratify=train[feature_cfg["target_column"]],
        random_state=config["seed"],
    )

    train_split.to_csv(processed_dir / "train_split.csv", index=False)
    valid_split.to_csv(processed_dir / "valid_split.csv", index=False)

    print(f"Saved {len(train_split)} train rows and {len(valid_split)} validation rows to {processed_dir}")


if __name__ == "__main__":
    main()

