"""Unit tests for database record preparation."""

import pandas as pd
import pytest

from src.database_loader import (
    prepare_review_records,
    validate_analysis_data,
)


def create_database_sample() -> pd.DataFrame:
    """Create a valid processed-review sample."""

    return pd.DataFrame(
        [
            {
                "review_id": "review_001",
                "review_text": "Fast and easy transfer",
                "rating": 5,
                "date": "2026-01-01",
                "bank": "Commercial Bank of Ethiopia",
                "source": "Google Play",
                "sentiment_label": "positive",
                "sentiment_score": 0.98,
                "sentiment_polarity": 0.98,
                "model_label": "positive",
                "identified_theme": (
                    "Transaction Performance & Reliability"
                ),
                "theme_keywords": "transfer",
            },
            {
                "review_id": "review_002",
                "review_text": "OTP is not received",
                "rating": 1,
                "date": "2026-01-02",
                "bank": "Bank of Abyssinia",
                "source": "Google Play",
                "sentiment_label": "negative",
                "sentiment_score": 0.99,
                "sentiment_polarity": -0.99,
                "model_label": "negative",
                "identified_theme": (
                    "Account Access & Authentication"
                ),
                "theme_keywords": None,
            },
        ]
    )


def test_valid_analysis_data_passes_validation() -> None:
    validate_analysis_data(create_database_sample())


def test_duplicate_review_ids_fail_validation() -> None:
    data = create_database_sample()
    data.loc[1, "review_id"] = "review_001"

    with pytest.raises(ValueError, match="Duplicate"):
        validate_analysis_data(data)


def test_invalid_rating_fails_validation() -> None:
    data = create_database_sample()
    data.loc[0, "rating"] = 8

    with pytest.raises(ValueError, match="Invalid ratings"):
        validate_analysis_data(data)


def test_unknown_bank_fails_validation() -> None:
    data = create_database_sample()
    data.loc[0, "bank"] = "Unknown Bank"

    with pytest.raises(ValueError, match="Unknown banks"):
        validate_analysis_data(data)


def test_records_are_database_ready() -> None:
    data = create_database_sample()

    bank_ids = {
        "Commercial Bank of Ethiopia": 1,
        "Bank of Abyssinia": 2,
    }

    records = prepare_review_records(
        data,
        bank_ids,
    )

    assert len(records) == 2
    assert records[0]["bank_id"] == 1
    assert records[0]["review_date"].isoformat() == "2026-01-01"
    assert records[0]["rating"] == 5
    assert records[1]["theme_keywords"] is None