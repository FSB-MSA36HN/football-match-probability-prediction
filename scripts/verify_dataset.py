#!/usr/bin/env python3
"""Quick gate: row counts, schema, and merge integrity for Kaggle dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"

EXPECTED = {
    "train.csv": 110_938,
    "test.csv": 72_711,
    "train_target_and_scores.csv": 110_938,
}


def main() -> int:
    errors: list[str] = []

    for name, expected_rows in EXPECTED.items():
        path = DATA / name
        if not path.exists():
            errors.append(f"missing: {path}")
            continue
        df = pd.read_csv(path, low_memory=False)
        if len(df) != expected_rows:
            errors.append(f"{name}: rows={len(df)} expected={expected_rows}")

    train = pd.read_csv(DATA / "train.csv", low_memory=False, usecols=["id"])
    scores = pd.read_csv(DATA / "train_target_and_scores.csv", low_memory=False, usecols=["id"])
    merged = train.merge(scores, on="id", how="inner")
    if len(merged) != len(train) or len(merged) != len(scores):
        errors.append(
            f"train/scores merge not 1:1: train={len(train)} scores={len(scores)} inner={len(merged)}"
        )

    train_cols = pd.read_csv(DATA / "train.csv", low_memory=False, nrows=0).columns
    for col in ("id", "target", "match_date"):
        if col not in train_cols:
            errors.append(f"train.csv missing column: {col}")

    dates = pd.read_csv(DATA / "train.csv", low_memory=False, usecols=["match_date"])
    dates["match_date"] = pd.to_datetime(dates["match_date"], errors="coerce")
    if dates["match_date"].min().year < 2019 or dates["match_date"].max().year > 2021:
        errors.append(
            f"train date range unexpected: {dates['match_date'].min()} .. {dates['match_date'].max()}"
        )

    if errors:
        print("FAIL")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("PASS")
    print(f"  train.csv: {EXPECTED['train.csv']} rows, {len(train_cols)} cols")
    print(f"  test.csv: {EXPECTED['test.csv']} rows")
    print(f"  train_target_and_scores.csv: {EXPECTED['train_target_and_scores.csv']} rows, merge 1:1")
    print(f"  date range: {dates['match_date'].min()} .. {dates['match_date'].max()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
