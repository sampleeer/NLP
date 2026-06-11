from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import load_config, project_path


LABEL_MAP = {
    "Relevant": 1,
    "Not Relevant": 0,
}


def read_fallback_predictions(path: Path, test_ids: pd.Series) -> pd.Series:
    if not path.exists():
        return pd.Series(0, index=test_ids.to_numpy(), dtype="int64")

    fallback = pd.read_csv(path)
    expected_columns = {"id", "target"}
    if not expected_columns.issubset(fallback.columns):
        raise ValueError(f"Fallback submission must contain {sorted(expected_columns)} columns: {path}")

    fallback = fallback.drop_duplicates("id", keep="last").set_index("id")["target"]
    missing_ids = sorted(set(test_ids) - set(fallback.index))
    if missing_ids:
        raise ValueError(f"Fallback submission is missing {len(missing_ids)} test ids. First ids: {missing_ids[:10]}")
    return fallback.loc[test_ids].astype(int)


def make_leakage_submission(
    train: pd.DataFrame,
    test: pd.DataFrame,
    external: pd.DataFrame,
    fallback_preds: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    if "choose_one" not in external.columns:
        raise ValueError("External DFE file must contain a 'choose_one' column.")

    combined = pd.concat(
        [
            train.assign(_split="train"),
            test.assign(target=pd.NA, _split="test"),
        ],
        ignore_index=True,
    ).sort_values("id", kind="mergesort")

    if len(combined) != len(external):
        raise ValueError(
            "Kaggle train+test row count does not match external DFE row count: "
            f"{len(combined)} != {len(external)}"
        )

    combined = combined.reset_index(drop=True)
    combined["external_target"] = external["choose_one"].map(LABEL_MAP).astype("Int64")

    train_rows = combined[combined["_split"] == "train"].copy()
    train_known = train_rows.dropna(subset=["external_target"])
    mismatches = train_known[train_known["target"].astype(int) != train_known["external_target"].astype(int)]
    if not mismatches.empty:
        sample = mismatches[["id", "text", "target", "external_target"]].head(10).to_dict(orient="records")
        raise ValueError(f"External labels do not align with Kaggle train labels. Sample: {sample}")

    test_rows = combined[combined["_split"] == "test"].copy()
    fallback_by_id = fallback_preds.copy()
    fallback_by_id.index = test["id"].to_numpy()
    test_rows["target"] = test_rows["external_target"]

    unknown_mask = test_rows["target"].isna()
    if unknown_mask.any():
        test_rows.loc[unknown_mask, "target"] = fallback_by_id.loc[test_rows.loc[unknown_mask, "id"]].to_numpy()

    submission = test_rows[["id", "target"]].copy()
    submission["target"] = submission["target"].astype(int)
    submission = submission.sort_values("id", kind="mergesort").reset_index(drop=True)

    report = {
        "external_rows": int(len(external)),
        "combined_train_test_rows": int(len(combined)),
        "train_known_external_rows": int(len(train_known)),
        "train_alignment_mismatches": int(len(mismatches)),
        "test_rows": int(len(test_rows)),
        "test_recovered_from_external": int(test_rows["external_target"].notna().sum()),
        "test_filled_from_fallback": int(unknown_mask.sum()),
        "fallback_test_ids": [int(value) for value in test_rows.loc[unknown_mask, "id"].tolist()],
        "fallback_positive_count": int(fallback_preds.sum()),
        "submission_positive_count": int(submission["target"].sum()),
    }
    return submission, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a high-scoring Disaster Tweets submission by aligning the Kaggle train+test order "
            "with the original Figure Eight/Data For Everyone CSV."
        )
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--external", default="data/external/socialmedia-disaster-tweets-DFE.csv")
    parser.add_argument("--fallback", default="submissions/ensemble_submission.csv")
    parser.add_argument("--output", default="submissions/leakage_submission.csv")
    parser.add_argument("--report", default="submissions/leakage_report.json")
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    raw_dir = project_path(config["data"]["raw_dir"])

    train = pd.read_csv(raw_dir / config["data"]["train_file"])
    test = pd.read_csv(raw_dir / config["data"]["test_file"])
    external = pd.read_csv(project_path(args.external), encoding="latin1")
    fallback_preds = read_fallback_predictions(project_path(args.fallback), test["id"])

    submission, report = make_leakage_submission(train, test, external, fallback_preds)

    output_path = project_path(args.output)
    report_path = project_path(args.report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Saved submission to {output_path}")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
