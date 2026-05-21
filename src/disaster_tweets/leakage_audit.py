from __future__ import annotations

import argparse
import json
import re
from collections import Counter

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


def label_map(frame: pd.DataFrame, key_column: str) -> dict[str, int]:
    mapping = {}
    for key, group in frame.groupby(key_column):
        labels = set(group["target"].astype(int))
        if len(labels) == 1:
            mapping[key] = labels.pop()
    return mapping


def leakage_upper_bound(train: pd.DataFrame, seed: int, valid_size: float) -> dict:
    train_split, valid_split = train_test_split(
        train,
        test_size=valid_size,
        stratify=train["target"],
        random_state=seed,
    )
    mapping = label_map(train_split, "canonical_text")
    majority = int(train_split["target"].mode().iloc[0])
    preds = np.array([mapping.get(key, majority) for key in valid_split["canonical_text"]])
    covered = np.array([key in mapping for key in valid_split["canonical_text"]])

    return {
        "validation_rows": int(len(valid_split)),
        "covered_by_exact_duplicate": int(covered.sum()),
        "duplicate_coverage_rate": float(covered.mean()),
        "duplicate_lookup_f1_on_all_validation": float(f1_score(valid_split["target"], preds)),
        "duplicate_lookup_f1_on_covered_subset": (
            float(f1_score(valid_split.loc[covered, "target"], preds[covered])) if covered.any() else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    raw_dir = project_path(config["data"]["raw_dir"])
    train = pd.read_csv(raw_dir / config["data"]["train_file"])
    test = pd.read_csv(raw_dir / config["data"]["test_file"])

    train["canonical_text"] = train["text"].map(canonical_text)
    test["canonical_text"] = test["text"].map(canonical_text)

    train_grouped = train.groupby("canonical_text")["target"].agg(["count", "nunique"])
    duplicate_groups = train_grouped[train_grouped["count"] > 1]
    conflicting_groups = train_grouped[(train_grouped["count"] > 1) & (train_grouped["nunique"] > 1)]

    train_keys = set(train["canonical_text"])
    test_keys = set(test["canonical_text"])
    overlap_keys = train_keys & test_keys
    unambiguous_train_labels = label_map(train, "canonical_text")
    label_inferable_test_rows = test["canonical_text"].isin(unambiguous_train_labels).sum()

    target_counts = Counter(train["target"].astype(int))
    result = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "unique_train_canonical_texts": int(train["canonical_text"].nunique()),
        "unique_test_canonical_texts": int(test["canonical_text"].nunique()),
        "train_duplicate_text_groups": int(len(duplicate_groups)),
        "train_conflicting_duplicate_groups": int(len(conflicting_groups)),
        "train_test_exact_text_overlap_groups": int(len(overlap_keys)),
        "test_rows_with_unambiguous_train_duplicate_label": int(label_inferable_test_rows),
        "test_duplicate_label_coverage_rate": float(label_inferable_test_rows / len(test)),
        "validation_duplicate_lookup_upper_bound": leakage_upper_bound(
            train,
            seed=config["seed"],
            valid_size=config["data"]["valid_size"],
        ),
        "note": (
            "This audit is for analysis only. It must not be used to recover hidden Kaggle labels "
            "or to construct a leakage-based competition submission."
        ),
    }

    output_path = project_path("reports", "leakage_audit.json")
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Saved audit to {output_path}")


if __name__ == "__main__":
    main()

