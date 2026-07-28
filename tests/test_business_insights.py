"""Unit tests for Task 4 business insights."""

import pandas as pd

from src.business_insights import (
    build_monthly_sentiment_trend,
    build_pain_point_summary,
    build_satisfaction_driver_summary,
    classify_satisfaction_driver,
)


def create_insight_sample() -> pd.DataFrame:
    """Create a small valid insight dataset."""

    return pd.DataFrame(
        [
            {
                "review_id": "r1",
                "review_text": "Very easy and convenient",
                "bank": "CBE",
                "date": "2026-01-01",
                "rating": 5,
                "sentiment_label": "positive",
                "sentiment_score": 0.98,
                "sentiment_polarity": 0.98,
                "identified_theme": (
                    "User Experience & General Satisfaction"
                ),
                "theme_keywords": "easy",
            },
            {
                "review_id": "r2",
                "review_text": "Fast transfer",
                "bank": "CBE",
                "date": "2026-02-01",
                "rating": 5,
                "sentiment_label": "positive",
                "sentiment_score": 0.95,
                "sentiment_polarity": 0.95,
                "identified_theme": (
                    "Transaction Performance & Reliability"
                ),
                "theme_keywords": "transfer",
            },
            {
                "review_id": "r3",
                "review_text": "Transfer failed",
                "bank": "CBE",
                "date": "2026-03-01",
                "rating": 1,
                "sentiment_label": "negative",
                "sentiment_score": 0.99,
                "sentiment_polarity": -0.99,
                "identified_theme": (
                    "Transaction Performance & Reliability"
                ),
                "theme_keywords": "transfer, failed",
            },
            {
                "review_id": "r4",
                "review_text": "OTP login error",
                "bank": "CBE",
                "date": "2026-03-02",
                "rating": 1,
                "sentiment_label": "negative",
                "sentiment_score": 0.97,
                "sentiment_polarity": -0.97,
                "identified_theme": (
                    "Account Access & Authentication"
                ),
                "theme_keywords": "login, otp",
            },
        ]
    )


def test_satisfaction_driver_classification() -> None:
    driver, keywords = classify_satisfaction_driver(
        "The application is fast and quick."
    )

    assert driver == "Speed & Efficiency"
    assert "fast" in keywords


def test_driver_percentages_sum_to_100() -> None:
    summary = build_satisfaction_driver_summary(
        create_insight_sample()
    )

    total_percentage = summary.groupby("bank")[
        "share_of_positive_reviews"
    ].sum()

    assert total_percentage.round(2).eq(100).all()


def test_pain_point_summary_excludes_general_theme() -> None:
    summary = build_pain_point_summary(
        create_insight_sample()
    )

    assert (
        "User Experience & General Satisfaction"
        not in summary["identified_theme"].values
    )
    assert summary["pain_point_rank"].min() == 1


def test_monthly_trend_is_generated() -> None:
    trend = build_monthly_sentiment_trend(
        create_insight_sample()
    )

    assert set(trend["month"]) == {
        "2026-01",
        "2026-02",
        "2026-03",
    }
    assert trend["polarity_ma3"].notna().all()