"""Review-data validation and preprocessing functions."""

from typing import Any

import pandas as pd

REQUIRED_RAW_COLUMNS = {
    "review_id",
    "review",
    "rating",
    "date",
    "bank",
    "source",
}

CLEAN_COLUMNS = ["review", "rating", "date", "bank", "source"]


def clean_reviews(
    raw_data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean scraped reviews and return the clean dataset and audit statistics.

    Cleaning rules:
    1. Remove duplicate, non-empty review IDs.
    2. Drop missing or blank review text.
    3. Drop missing, non-numeric, non-integer, or out-of-range ratings.
    4. Drop invalid dates and normalize valid dates to YYYY-MM-DD.
    5. Return exactly the five columns required by the assignment.
    """

    missing_columns = REQUIRED_RAW_COLUMNS.difference(raw_data.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    working = raw_data.copy()
    raw_rows = len(working)

    # Remove duplicate review IDs while retaining rows with missing IDs.
    review_ids = working["review_id"].astype("string").str.strip()
    has_review_id = review_ids.notna() & review_ids.ne("")

    duplicate_mask = has_review_id & working.duplicated(
        subset=["bank", "review_id"],
        keep="first",
    )
    duplicate_count = int(duplicate_mask.sum())
    working = working.loc[~duplicate_mask].copy()

    # Identify missing required fields.
    review_text = working["review"].astype("string")
    missing_review_mask = review_text.isna() | review_text.str.strip().eq("")

    rating_text = working["rating"].astype("string")
    missing_rating_mask = (
        working["rating"].isna() | rating_text.str.strip().eq("")
    )

    missing_review_count = int(missing_review_mask.sum())
    missing_rating_count = int(missing_rating_mask.sum())

    missing_required_mask = missing_review_mask | missing_rating_mask
    missing_required_count = int(missing_required_mask.sum())

    working = working.loc[~missing_required_mask].copy()

    # Validate ratings.
    numeric_rating = pd.to_numeric(working["rating"], errors="coerce")
    valid_rating_mask = (
        numeric_rating.notna()
        & numeric_rating.between(1, 5)
        & numeric_rating.mod(1).eq(0)
    )

    invalid_rating_count = int((~valid_rating_mask).sum())
    working = working.loc[valid_rating_mask].copy()
    working["rating"] = numeric_rating.loc[valid_rating_mask].astype("int64")

    # Validate and normalize dates.
    parsed_dates = pd.to_datetime(
        working["date"],
        format="mixed",
        errors="coerce",
        utc=True,
    )
    invalid_date_mask = parsed_dates.isna()
    invalid_date_count = int(invalid_date_mask.sum())

    working = working.loc[~invalid_date_mask].copy()
    parsed_dates = parsed_dates.loc[~invalid_date_mask]

    working["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # Normalize whitespace without removing meaningful punctuation.
    working["review"] = (
        working["review"]
        .astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    working["bank"] = working["bank"].astype("string").str.strip()
    working["source"] = (
        working["source"]
        .fillna("Google Play")
        .astype("string")
        .str.strip()
    )

    clean_data = working[CLEAN_COLUMNS].reset_index(drop=True)

    denominator = max(raw_rows - duplicate_count, 1)
    missing_required_percent = round(
        100 * missing_required_count / denominator,
        2,
    )

    audit = {
        "raw_rows": int(raw_rows),
        "duplicate_review_ids_removed": duplicate_count,
        "missing_review_text_rows": missing_review_count,
        "missing_rating_rows": missing_rating_count,
        "missing_required_rows_removed": missing_required_count,
        "missing_required_percent": missing_required_percent,
        "invalid_rating_rows_removed": invalid_rating_count,
        "invalid_date_rows_removed": invalid_date_count,
        "clean_rows": int(len(clean_data)),
    }

    return clean_data, audit