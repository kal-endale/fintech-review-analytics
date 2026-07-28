"""Execute Task 2 sentiment and thematic analysis."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.nlp_analysis import (
    MODEL_NAME,
    add_review_ids,
    assign_themes,
    extract_tfidf_keywords,
    run_sentiment_analysis,
)

INPUT_PATH = Path(
    "data/processed/google_play_reviews_clean.csv"
)
ANALYSIS_PATH = Path(
    "data/processed/review_analysis.csv"
)
KEYWORDS_PATH = Path(
    "data/processed/tfidf_keywords_by_bank.csv"
)
BANK_SENTIMENT_PATH = Path(
    "data/processed/sentiment_by_bank.csv"
)
BANK_RATING_SENTIMENT_PATH = Path(
    "data/processed/sentiment_by_bank_and_rating.csv"
)
THEME_SUMMARY_PATH = Path(
    "data/processed/theme_by_bank.csv"
)
METADATA_PATH = Path(
    "data/processed/task2_analysis_metadata.json"
)

REQUIRED_COLUMNS = {
    "review",
    "rating",
    "date",
    "bank",
    "source",
}


def parse_arguments() -> argparse.Namespace:
    """Read command-line configuration."""

    parser = argparse.ArgumentParser(
        description="Run sentiment and thematic analysis."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Path to the cleaned Task 1 CSV.",
    )
    parser.add_argument(
        "--neutral-threshold",
        type=float,
        default=0.70,
        help=(
            "Model confidence below which a prediction is treated "
            "as neutral."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Transformer inference batch size.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Number of reviews submitted per progress chunk.",
    )
    parser.add_argument(
        "--top-keywords",
        type=int,
        default=15,
        help="Number of TF-IDF keywords retained per bank.",
    )

    return parser.parse_args()


def validate_input(data: pd.DataFrame) -> None:
    """Validate the clean Task 1 dataset."""

    missing_columns = REQUIRED_COLUMNS.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Input dataset is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("The input dataset is empty.")

    if data["review"].isna().any():
        raise ValueError("The input contains missing review text.")

    if data["rating"].isna().any():
        raise ValueError("The input contains missing ratings.")

    if not data["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")


def build_sentiment_by_bank(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate sentiment distribution and scores by bank."""

    summary = (
        data.groupby(
            ["bank", "sentiment_label"],
            observed=True,
        )
        .agg(
            review_count=("review_id", "size"),
            mean_confidence=("sentiment_score", "mean"),
            mean_polarity=("sentiment_polarity", "mean"),
        )
        .reset_index()
    )

    bank_totals = summary.groupby("bank")[
        "review_count"
    ].transform("sum")

    summary["sentiment_percentage"] = (
        100 * summary["review_count"] / bank_totals
    )

    numeric_columns = [
        "mean_confidence",
        "mean_polarity",
        "sentiment_percentage",
    ]
    summary[numeric_columns] = summary[numeric_columns].round(4)

    return summary.sort_values(
        ["bank", "sentiment_label"]
    ).reset_index(drop=True)


def build_sentiment_by_bank_and_rating(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate sentiment indicators by bank and star rating."""

    working = data.copy()

    working["positive_review"] = (
        working["sentiment_label"] == "positive"
    ).astype(int)
    working["neutral_review"] = (
        working["sentiment_label"] == "neutral"
    ).astype(int)
    working["negative_review"] = (
        working["sentiment_label"] == "negative"
    ).astype(int)

    summary = (
        working.groupby(
            ["bank", "rating"],
            observed=True,
        )
        .agg(
            review_count=("review_id", "size"),
            positive_count=("positive_review", "sum"),
            neutral_count=("neutral_review", "sum"),
            negative_count=("negative_review", "sum"),
            mean_confidence=("sentiment_score", "mean"),
            mean_polarity=("sentiment_polarity", "mean"),
        )
        .reset_index()
    )

    for label in ["positive", "neutral", "negative"]:
        summary[f"{label}_percentage"] = (
            100
            * summary[f"{label}_count"]
            / summary["review_count"]
        )

    numeric_columns = [
        "mean_confidence",
        "mean_polarity",
        "positive_percentage",
        "neutral_percentage",
        "negative_percentage",
    ]
    summary[numeric_columns] = summary[numeric_columns].round(4)

    return summary.sort_values(
        ["bank", "rating"]
    ).reset_index(drop=True)


def build_theme_summary(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate theme counts and percentages by bank."""

    summary = (
        data.groupby(
            ["bank", "identified_theme"],
            observed=True,
        )
        .agg(
            review_count=("review_id", "size"),
            mean_polarity=("sentiment_polarity", "mean"),
        )
        .reset_index()
    )

    bank_totals = summary.groupby("bank")[
        "review_count"
    ].transform("sum")

    summary["theme_percentage"] = (
        100 * summary["review_count"] / bank_totals
    )

    summary["mean_polarity"] = summary[
        "mean_polarity"
    ].round(4)
    summary["theme_percentage"] = summary[
        "theme_percentage"
    ].round(4)

    return summary.sort_values(
        ["bank", "review_count"],
        ascending=[True, False],
    ).reset_index(drop=True)


def dictionary_counts(
    data: pd.DataFrame,
    column: str,
) -> dict[str, int]:
    """Create JSON-compatible value counts."""

    return {
        str(key): int(value)
        for key, value in data[column].value_counts().items()
    }


def build_metadata(
    analysis_data: pd.DataFrame,
    neutral_threshold: float,
    keywords: pd.DataFrame,
) -> dict[str, Any]:
    """Create Task 2 execution metadata."""

    sentiment_coverage = round(
        100
        * analysis_data["sentiment_label"].notna().mean(),
        2,
    )

    return {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": MODEL_NAME,
        "neutral_threshold": neutral_threshold,
        "review_count": int(len(analysis_data)),
        "sentiment_coverage_percent": sentiment_coverage,
        "minimum_date": analysis_data["date"].min(),
        "maximum_date": analysis_data["date"].max(),
        "reviews_by_bank": dictionary_counts(
            analysis_data,
            "bank",
        ),
        "sentiment_distribution": dictionary_counts(
            analysis_data,
            "sentiment_label",
        ),
        "theme_distribution": dictionary_counts(
            analysis_data,
            "identified_theme",
        ),
        "tfidf_keywords_generated": int(len(keywords)),
        "output_files": {
            "review_analysis": str(ANALYSIS_PATH),
            "tfidf_keywords": str(KEYWORDS_PATH),
            "sentiment_by_bank": str(BANK_SENTIMENT_PATH),
            "sentiment_by_bank_and_rating": str(
                BANK_RATING_SENTIMENT_PATH
            ),
            "theme_by_bank": str(THEME_SUMMARY_PATH),
        },
    }


def main() -> None:
    """Run the full Task 2 analysis pipeline."""

    args = parse_arguments()

    print(f"Loading clean reviews from: {args.input}")
    clean_data = pd.read_csv(args.input)

    validate_input(clean_data)

    print(f"Reviews loaded: {len(clean_data):,}")

    analysis_data = add_review_ids(clean_data)

    sentiment_results = run_sentiment_analysis(
        analysis_data["review"].astype(str).tolist(),
        neutral_threshold=args.neutral_threshold,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
    )

    if len(sentiment_results) != len(analysis_data):
        raise RuntimeError(
            "Sentiment output count does not match review count."
        )

    analysis_data = pd.concat(
        [
            analysis_data.reset_index(drop=True),
            sentiment_results.reset_index(drop=True),
        ],
        axis=1,
    )

    analysis_data = assign_themes(analysis_data)

    keywords = extract_tfidf_keywords(
        analysis_data,
        top_n=args.top_keywords,
        min_document_frequency=2,
    )

    bank_sentiment = build_sentiment_by_bank(
        analysis_data
    )
    bank_rating_sentiment = (
        build_sentiment_by_bank_and_rating(
            analysis_data
        )
    )
    theme_summary = build_theme_summary(
        analysis_data
    )

    # Preserve the original fields needed by Task 3.
    analysis_output = analysis_data.rename(
        columns={"review": "review_text"}
    )

    output_columns = [
        "review_id",
        "review_text",
        "rating",
        "date",
        "bank",
        "source",
        "sentiment_label",
        "sentiment_score",
        "sentiment_polarity",
        "model_label",
        "identified_theme",
        "theme_keywords",
    ]
    analysis_output = analysis_output[output_columns]

    ANALYSIS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis_output.to_csv(
        ANALYSIS_PATH,
        index=False,
        encoding="utf-8",
    )
    keywords.to_csv(
        KEYWORDS_PATH,
        index=False,
        encoding="utf-8",
    )
    bank_sentiment.to_csv(
        BANK_SENTIMENT_PATH,
        index=False,
        encoding="utf-8",
    )
    bank_rating_sentiment.to_csv(
        BANK_RATING_SENTIMENT_PATH,
        index=False,
        encoding="utf-8",
    )
    theme_summary.to_csv(
        THEME_SUMMARY_PATH,
        index=False,
        encoding="utf-8",
    )

    metadata = build_metadata(
        analysis_data,
        neutral_threshold=args.neutral_threshold,
        keywords=keywords,
    )

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(
            metadata,
            metadata_file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nTASK 2 SENTIMENT SUMMARY")
    print("-" * 80)
    print(bank_sentiment.to_string(index=False))

    print("\nTASK 2 THEME SUMMARY")
    print("-" * 80)
    print(theme_summary.to_string(index=False))

    print("\nTOP TF-IDF KEYWORDS BY BANK")
    print("-" * 80)

    for bank, bank_keywords in keywords.groupby("bank"):
        keyword_list = ", ".join(
            bank_keywords.sort_values("rank")[
                "keyword"
            ].tolist()
        )
        print(f"{bank}: {keyword_list}")

    print("\nTASK 2 VALIDATION")
    print("-" * 80)
    print(
        f"Reviews analyzed: {len(analysis_output):,}"
    )
    print(
        "Sentiment coverage: "
        f"{metadata['sentiment_coverage_percent']}%"
    )
    print(
        "Distinct identified themes: "
        f"{analysis_output['identified_theme'].nunique()}"
    )
    print(
        "Review IDs unique: "
        f"{analysis_output['review_id'].is_unique}"
    )

    print("\nOutputs saved locally:")
    for output_name, output_path in metadata[
        "output_files"
    ].items():
        print(f"- {output_name}: {output_path}")


if __name__ == "__main__":
    main()