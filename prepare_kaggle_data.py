"""Prepare a Kaggle star-review CSV for FeedbackLens and manual topic labeling."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def prepare_reviews(input_csv: str, output_csv: str, sample_size: int = 1000, seed: int = 42):
    source = pd.read_csv(input_csv)
    required = {"reviews.text", "reviews.rating"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(
            "Expected the Datafiniti Kaggle columns reviews.text and reviews.rating; "
            f"missing: {', '.join(sorted(missing))}"
        )

    frame = pd.DataFrame({
        "review": source["reviews.text"].astype("string").str.strip(),
        "rating": pd.to_numeric(source["reviews.rating"], errors="coerce"),
    }).dropna(subset=["review", "rating"])
    frame = frame[frame["review"].ne("") & frame["rating"].between(1, 5)]

    ratings = frame["rating"].to_numpy(dtype=float)
    sentiment = np.select(
        [ratings <= 2, ratings == 3, ratings >= 4],
        ["Negative", "Neutral", "Positive"],
        default="",
    )
    prepared = pd.DataFrame({"review": frame["review"].to_numpy(), "sentiment": sentiment})
    if sample_size > 0 and len(prepared) > sample_size:
        prepared = prepared.sample(n=sample_size, random_state=seed)
    prepared["topic"] = ""
    prepared = prepared[["review", "sentiment", "topic"]].reset_index(drop=True)
    prepared.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(prepared):,} reviews to {output_csv}")
    print("Fill each blank topic with Delivery, Price, Product Quality, Customer Service, or Payment before uploading it to FeedbackLens.")
    print(prepared["sentiment"].value_counts().to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", help="Path to Kaggle's Datafiniti CSV")
    parser.add_argument("output_csv", help="Path for the FeedbackLens labeling CSV")
    parser.add_argument("--sample-size", type=int, default=1000, help="Rows to prepare; use 0 for all rows (default: 1000)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_reviews(args.input_csv, args.output_csv, args.sample_size, args.seed)


if __name__ == "__main__":
    main()
