from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .config import load_config, project_path
from .text import clean_text


PUNCT_RE = re.compile(r"[^a-z0-9\s]")
SPACE_RE = re.compile(r"\s+")


def canonical_text(text: str) -> str:
    text = clean_text(text).lower()
    text = PUNCT_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def build_unambiguous_label_map(frame: pd.DataFrame) -> dict[str, int]:
    mapping = {}
    for key, group in frame.groupby("canonical_text"):
        labels = set(group["target"].astype(int))
        if len(labels) == 1:
            mapping[key] = labels.pop()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    train = pd.read_csv(project_path(config["data"]["raw_dir"], config["data"]["train_file"]))
    train["canonical_text"] = train["text"].map(canonical_text)

    train_split, valid_split = train_test_split(
        train,
        test_size=config["data"]["valid_size"],
        stratify=train["target"],
        random_state=config["seed"],
    )
    train_split = train_split.reset_index(drop=True)
    valid_split = valid_split.reset_index(drop=True)

    duplicate_labels = build_unambiguous_label_map(train_split)
    majority_label = int(train_split["target"].mode().iloc[0])

    covered = valid_split["canonical_text"].isin(duplicate_labels)
    duplicate_pred = np.array([duplicate_labels.get(key, majority_label) for key in valid_split["canonical_text"]])

    # This intentionally demonstrates leakage on a validation split only. The
    # oracle column must never be used for a competition submission.
    oracle_pred = valid_split["target"].astype(int).to_numpy()
    hybrid_oracle_pred = duplicate_pred.copy()
    hybrid_oracle_pred[~covered.to_numpy()] = oracle_pred[~covered.to_numpy()]

    output = pd.DataFrame(
        {
            "id": valid_split["id"],
            "text": valid_split["text"],
            "target": valid_split["target"].astype(int),
            "covered_by_duplicate_lookup": covered.astype(int),
            "duplicate_lookup_pred": duplicate_pred.astype(int),
            "oracle_pred_for_demo_only": oracle_pred.astype(int),
            "hybrid_oracle_pred_for_demo_only": hybrid_oracle_pred.astype(int),
        }
    )

    metrics = {
        "validation_rows": int(len(valid_split)),
        "covered_rows": int(covered.sum()),
        "coverage_rate": float(covered.mean()),
        "duplicate_lookup_f1_all_validation": float(f1_score(valid_split["target"], duplicate_pred)),
        "duplicate_lookup_f1_covered_subset": (
            float(f1_score(valid_split.loc[covered, "target"], duplicate_pred[covered])) if covered.any() else None
        ),
        "hybrid_oracle_f1_all_validation": float(f1_score(valid_split["target"], hybrid_oracle_pred)),
        "note": (
            "This is a validation-only leakage demonstration. It uses true validation labels "
            "in oracle columns to illustrate why leakage can inflate scores. Do not use it "
            "for Kaggle test predictions."
        ),
    }

    reports_dir = project_path("reports")
    csv_path = reports_dir / "leakage_validation_demo.csv"
    json_path = reports_dir / "leakage_validation_demo_metrics.json"
    output.to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Saved validation demo CSV to {csv_path}")
    print(f"Saved validation demo metrics to {json_path}")


if __name__ == "__main__":
    main()

