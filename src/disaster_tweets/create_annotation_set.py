from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import load_config, project_path
from .text import build_text, clean_text


SPACE_RE = re.compile(r"\s+")


def canonicalize(text: str) -> str:
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return SPACE_RE.sub(" ", text).strip()


def load_baseline_scores(config: dict, texts: pd.Series) -> tuple[np.ndarray, float] | tuple[None, None]:
    model_path = project_path(config["outputs"]["models_dir"], "baseline.joblib")
    meta_path = project_path(config["outputs"]["models_dir"], "baseline_meta.json")
    if not model_path.exists() or not meta_path.exists():
        return None, None

    model = joblib.load(model_path)
    scores = model.predict_proba(texts)[:, 1]
    threshold = pd.read_json(meta_path, typ="series").get("threshold", 0.5)
    return scores, float(threshold)


def add_reason(row: pd.Series) -> str:
    reasons = []
    if row["is_conflicting_duplicate"]:
        reasons.append("conflicting_duplicate")
    elif row["is_duplicate"]:
        reasons.append("duplicate_text")
    if row["baseline_error"]:
        reasons.append("baseline_disagrees_with_kaggle")
    if row["baseline_uncertain"]:
        reasons.append("baseline_uncertain")
    if row["token_count"] <= 6:
        reasons.append("short_context")
    if not reasons:
        reasons.append("random_control")
    return ";".join(reasons)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--output", default="data/annotations/manual_review.csv")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    raw_dir = project_path(config["data"]["raw_dir"])
    train = pd.read_csv(raw_dir / config["data"]["train_file"])
    feature_cfg = config["features"]
    target_column = feature_cfg["target_column"]

    train["clean_text"] = [
        build_text(row, feature_cfg["use_keyword"], feature_cfg["use_location"])
        for row in train.to_dict(orient="records")
    ]
    train["canonical_text"] = train["text"].map(canonicalize)
    train["token_count"] = train["text"].fillna("").str.split().str.len()

    grouped = train.groupby("canonical_text")
    duplicate_sizes = grouped["id"].transform("size")
    duplicate_label_counts = grouped[target_column].transform("nunique")
    duplicate_group_labels = grouped[target_column].agg(lambda labels: ",".join(map(str, sorted(set(labels)))))
    train["duplicate_group_size"] = duplicate_sizes
    train["duplicate_group_labels"] = train["canonical_text"].map(duplicate_group_labels)
    train["is_duplicate"] = duplicate_sizes > 1
    train["is_conflicting_duplicate"] = duplicate_label_counts > 1

    scores, threshold = load_baseline_scores(config, train["clean_text"])
    if scores is None:
        train["baseline_score"] = np.nan
        train["baseline_pred"] = pd.NA
        train["baseline_error"] = False
        train["baseline_uncertain"] = False
    else:
        train["baseline_score"] = scores
        train["baseline_pred"] = (scores >= threshold).astype(int)
        train["baseline_error"] = train["baseline_pred"] != train[target_column]
        train["baseline_uncertain"] = np.abs(scores - 0.5) <= 0.15

    train["candidate_reason"] = train.apply(add_reason, axis=1)
    train["priority"] = 5
    train.loc[train["candidate_reason"].str.contains("conflicting_duplicate"), "priority"] = 0
    train.loc[train["candidate_reason"].str.contains("baseline_disagrees"), "priority"] = 1
    train.loc[train["candidate_reason"].str.contains("baseline_uncertain"), "priority"] = 2
    train.loc[train["candidate_reason"].str.contains("duplicate_text"), "priority"] = 3
    train.loc[train["candidate_reason"].str.contains("short_context"), "priority"] = 4

    selected = (
        train.sort_values(["priority", "baseline_score", "id"], ascending=[True, True, True])
        .drop_duplicates("canonical_text", keep="first")
        .head(args.sample_size)
        .copy()
    )
    selected["manual_label"] = ""
    selected["confidence"] = ""
    selected["annotation_note"] = ""

    columns = [
        "id",
        "keyword",
        "location",
        "text",
        "target",
        "clean_text",
        "duplicate_group_size",
        "duplicate_group_labels",
        "candidate_reason",
        "baseline_score",
        "baseline_pred",
        "manual_label",
        "confidence",
        "annotation_note",
    ]
    selected = selected[columns].rename(columns={"target": "kaggle_target"})

    output_path = project_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)

    reason_counts = selected["candidate_reason"].str.get_dummies(sep=";").sum().sort_values(ascending=False)
    print(f"Saved {len(selected)} annotation candidates to {output_path}")
    print(reason_counts.to_string())
    print("Fill manual_label with 0 or 1 before running evaluate_curated_subset.py")


if __name__ == "__main__":
    main()
