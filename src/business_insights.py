"""Business insight extraction for Task 4."""

import re
from collections import Counter
from typing import Any

import pandas as pd

from src.nlp_analysis import normalize_text

POSITIVE_DRIVER_KEYWORDS = {
    "Ease of Use & Navigation": [
        "easy",
        "easy to use",
        "user friendly",
        "simple",
        "convenient",
        "smooth",
        "navigation",
        "navigate",
    ],
    "Speed & Efficiency": [
        "fast",
        "quick",
        "faster",
        "instant",
        "instantly",
        "speed",
        "efficient",
    ],
    "Reliability & Functionality": [
        "reliable",
        "works",
        "working",
        "stable",
        "functional",
        "useful",
        "helpful",
    ],
    "Design & Interface": [
        "interface",
        "ui",
        "design",
        "layout",
        "attractive",
        "beautiful",
    ],
    "Overall App Satisfaction": [
        "good",
        "great",
        "best",
        "excellent",
        "amazing",
        "nice",
        "love",
        "perfect",
    ],
}

DEFAULT_POSITIVE_DRIVER = "Overall App Satisfaction"

GENERAL_THEME = "User Experience & General Satisfaction"


def keyword_present(text: str, keyword: str) -> bool:
    """Check for a complete keyword or phrase."""

    pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"
    return bool(re.search(pattern, text))


def classify_satisfaction_driver(
    text: Any,
) -> tuple[str, str]:
    """Classify one positive review into its leading driver."""

    normalized = normalize_text(text)
    matches: dict[str, list[str]] = {}
    scores: dict[str, int] = {}

    for driver, keywords in POSITIVE_DRIVER_KEYWORDS.items():
        matched = [
            keyword
            for keyword in keywords
            if keyword_present(normalized, keyword)
        ]

        matches[driver] = matched
        scores[driver] = sum(
            2 if " " in keyword else 1
            for keyword in matched
        )

    leading_driver = max(scores, key=scores.get)

    if scores[leading_driver] == 0:
        return DEFAULT_POSITIVE_DRIVER, ""

    return leading_driver, ", ".join(matches[leading_driver])


def summarize_keywords(values: pd.Series) -> str:
    """Return the three most frequent matched keywords."""

    counter: Counter[str] = Counter()

    for value in values.dropna():
        for keyword in str(value).split(","):
            cleaned_keyword = keyword.strip()

            if cleaned_keyword:
                counter[cleaned_keyword] += 1

    return ", ".join(
        keyword
        for keyword, _ in counter.most_common(3)
    )


def build_satisfaction_driver_summary(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize positive-review drivers by bank."""

    positive = data[
        data["sentiment_label"] == "positive"
    ].copy()

    classifications = positive["review_text"].apply(
        classify_satisfaction_driver
    )

    positive["satisfaction_driver"] = (
        classifications.str[0]
    )
    positive["driver_keywords"] = classifications.str[1]

    summary = (
        positive.groupby(
            ["bank", "satisfaction_driver"],
            observed=True,
        )
        .agg(
            review_count=("review_id", "size"),
            mean_confidence=("sentiment_score", "mean"),
            keyword_examples=(
                "driver_keywords",
                summarize_keywords,
            ),
        )
        .reset_index()
    )

    positive_totals = summary.groupby("bank")[
        "review_count"
    ].transform("sum")

    summary["share_of_positive_reviews"] = (
        100 * summary["review_count"] / positive_totals
    )

    summary["mean_confidence"] = summary[
        "mean_confidence"
    ].round(4)
    summary["share_of_positive_reviews"] = summary[
        "share_of_positive_reviews"
    ].round(4)

    summary["driver_rank"] = (
        summary.groupby("bank")["review_count"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    return summary.sort_values(
        ["bank", "driver_rank"]
    ).reset_index(drop=True)


def build_pain_point_summary(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Rank specific pain points using frequency and sentiment severity.

    Severity index = negative review count × absolute mean polarity.
    """

    negative = data[
        (data["sentiment_label"] == "negative")
        & (data["identified_theme"] != GENERAL_THEME)
    ].copy()

    negative_totals = (
        data[data["sentiment_label"] == "negative"]
        .groupby("bank")
        .size()
        .rename("total_negative_reviews")
    )

    summary = (
        negative.groupby(
            ["bank", "identified_theme"],
            observed=True,
        )
        .agg(
            negative_review_count=("review_id", "size"),
            mean_polarity=("sentiment_polarity", "mean"),
            keyword_examples=(
                "theme_keywords",
                summarize_keywords,
            ),
        )
        .reset_index()
        .merge(
            negative_totals,
            on="bank",
            how="left",
        )
    )

    summary["share_of_negative_reviews"] = (
        100
        * summary["negative_review_count"]
        / summary["total_negative_reviews"]
    )

    summary["severity_index"] = (
        summary["negative_review_count"]
        * summary["mean_polarity"].abs()
    )

    summary["mean_polarity"] = summary[
        "mean_polarity"
    ].round(4)
    summary["share_of_negative_reviews"] = summary[
        "share_of_negative_reviews"
    ].round(4)
    summary["severity_index"] = summary[
        "severity_index"
    ].round(4)

    summary["pain_point_rank"] = (
        summary.groupby("bank")["severity_index"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    return summary.sort_values(
        ["bank", "pain_point_rank"]
    ).reset_index(drop=True)


def build_rating_distribution(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate rating counts and percentages by bank."""

    summary = (
        data.groupby(
            ["bank", "rating"],
            observed=True,
        )
        .agg(review_count=("review_id", "size"))
        .reset_index()
    )

    bank_totals = summary.groupby("bank")[
        "review_count"
    ].transform("sum")

    summary["rating_percentage"] = (
        100 * summary["review_count"] / bank_totals
    ).round(4)

    return summary


def build_monthly_sentiment_trend(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate monthly polarity and three-month moving averages."""

    working = data.copy()

    working["date"] = pd.to_datetime(
        working["date"],
        format="mixed",
        errors="raise",
    )
    working["month"] = (
        working["date"].dt.to_period("M").astype(str)
    )

    summary = (
        working.groupby(
            ["bank", "month"],
            observed=True,
        )
        .agg(
            review_count=("review_id", "size"),
            mean_polarity=("sentiment_polarity", "mean"),
            average_rating=("rating", "mean"),
        )
        .reset_index()
        .sort_values(["bank", "month"])
    )

    summary["polarity_ma3"] = (
        summary.groupby("bank")["mean_polarity"]
        .transform(
            lambda values: values.rolling(
                window=3,
                min_periods=1,
            ).mean()
        )
    )

    summary[
        [
            "mean_polarity",
            "average_rating",
            "polarity_ma3",
        ]
    ] = summary[
        [
            "mean_polarity",
            "average_rating",
            "polarity_ma3",
        ]
    ].round(4)

    return summary