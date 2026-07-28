"""Validation, transformation, and PostgreSQL loading utilities."""

from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from src.data_collection import BANK_APPS

REQUIRED_ANALYSIS_COLUMNS = {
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
}

VALID_SENTIMENT_LABELS = {
    "positive",
    "neutral",
    "negative",
}

VALID_MODEL_LABELS = {
    "positive",
    "negative",
}

BANK_UPSERT_QUERY = text(
    """
    INSERT INTO banks (
        bank_name,
        app_name,
        app_id
    )
    VALUES (
        :bank_name,
        :app_name,
        :app_id
    )
    ON CONFLICT (bank_name)
    DO UPDATE SET
        app_name = EXCLUDED.app_name,
        app_id = EXCLUDED.app_id,
        updated_at = CURRENT_TIMESTAMP
    RETURNING
        bank_id,
        bank_name;
    """
)

REVIEW_UPSERT_QUERY = text(
    """
    INSERT INTO reviews (
        review_id,
        bank_id,
        review_text,
        rating,
        review_date,
        sentiment_label,
        sentiment_score,
        sentiment_polarity,
        model_label,
        identified_theme,
        theme_keywords,
        source
    )
    VALUES (
        :review_id,
        :bank_id,
        :review_text,
        :rating,
        :review_date,
        :sentiment_label,
        :sentiment_score,
        :sentiment_polarity,
        :model_label,
        :identified_theme,
        :theme_keywords,
        :source
    )
    ON CONFLICT (review_id)
    DO UPDATE SET
        bank_id = EXCLUDED.bank_id,
        review_text = EXCLUDED.review_text,
        rating = EXCLUDED.rating,
        review_date = EXCLUDED.review_date,
        sentiment_label = EXCLUDED.sentiment_label,
        sentiment_score = EXCLUDED.sentiment_score,
        sentiment_polarity = EXCLUDED.sentiment_polarity,
        model_label = EXCLUDED.model_label,
        identified_theme = EXCLUDED.identified_theme,
        theme_keywords = EXCLUDED.theme_keywords,
        source = EXCLUDED.source,
        updated_at = CURRENT_TIMESTAMP;
    """
)


def validate_analysis_data(data: pd.DataFrame) -> None:
    """Validate the processed Task 2 dataset before insertion."""

    missing_columns = REQUIRED_ANALYSIS_COLUMNS.difference(
        data.columns
    )

    if missing_columns:
        raise ValueError(
            "Analysis dataset is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("The analysis dataset is empty.")

    required_non_null = REQUIRED_ANALYSIS_COLUMNS.difference(
        {"theme_keywords"}
    )

    null_counts = data[list(required_non_null)].isna().sum()
    columns_with_nulls = null_counts[null_counts > 0]

    if not columns_with_nulls.empty:
        raise ValueError(
            "Required columns contain nulls: "
            f"{columns_with_nulls.to_dict()}"
        )

    review_ids = data["review_id"].astype(str).str.strip()

    if review_ids.eq("").any():
        raise ValueError("Blank review IDs were found.")

    if review_ids.duplicated().any():
        duplicate_count = int(review_ids.duplicated().sum())
        raise ValueError(
            f"Duplicate review IDs found: {duplicate_count}"
        )

    numeric_ratings = pd.to_numeric(
        data["rating"],
        errors="coerce",
    )

    valid_ratings = (
        numeric_ratings.notna()
        & numeric_ratings.between(1, 5)
        & numeric_ratings.mod(1).eq(0)
    )

    if not valid_ratings.all():
        raise ValueError("Invalid ratings were found.")

    parsed_dates = pd.to_datetime(
        data["date"],
        format="mixed",
        errors="coerce",
    )

    if parsed_dates.isna().any():
        raise ValueError("Invalid review dates were found.")

    sentiment_labels = set(
        data["sentiment_label"].astype(str).str.lower()
    )
    invalid_sentiment_labels = (
        sentiment_labels.difference(VALID_SENTIMENT_LABELS)
    )

    if invalid_sentiment_labels:
        raise ValueError(
            "Invalid sentiment labels: "
            f"{sorted(invalid_sentiment_labels)}"
        )

    model_labels = set(
        data["model_label"].astype(str).str.lower()
    )
    invalid_model_labels = model_labels.difference(
        VALID_MODEL_LABELS
    )

    if invalid_model_labels:
        raise ValueError(
            f"Invalid model labels: "
            f"{sorted(invalid_model_labels)}"
        )

    confidence = pd.to_numeric(
        data["sentiment_score"],
        errors="coerce",
    )

    if (
        confidence.isna().any()
        or not confidence.between(0, 1).all()
    ):
        raise ValueError(
            "Sentiment scores must be between 0 and 1."
        )

    polarity = pd.to_numeric(
        data["sentiment_polarity"],
        errors="coerce",
    )

    if (
        polarity.isna().any()
        or not polarity.between(-1, 1).all()
    ):
        raise ValueError(
            "Sentiment polarity must be between -1 and 1."
        )

    unknown_banks = set(data["bank"]).difference(
        BANK_APPS
    )

    if unknown_banks:
        raise ValueError(
            f"Unknown banks found: {sorted(unknown_banks)}"
        )


def upsert_banks(
    connection: Connection,
) -> dict[str, int]:
    """Insert bank metadata and return bank-name to ID mappings."""

    bank_ids: dict[str, int] = {}

    for bank_name, app_details in BANK_APPS.items():
        result = connection.execute(
            BANK_UPSERT_QUERY,
            {
                "bank_name": bank_name,
                "app_name": app_details["app_name"],
                "app_id": app_details["app_id"],
            },
        ).mappings().one()

        bank_ids[str(result["bank_name"])] = int(
            result["bank_id"]
        )

    return bank_ids


def prepare_review_records(
    data: pd.DataFrame,
    bank_ids: dict[str, int],
) -> list[dict[str, Any]]:
    """Convert the analysis DataFrame into database-ready records."""

    validate_analysis_data(data)

    missing_bank_ids = set(data["bank"]).difference(
        bank_ids
    )

    if missing_bank_ids:
        raise ValueError(
            "Database bank IDs are missing for: "
            f"{sorted(missing_bank_ids)}"
        )

    working = data.copy()

    working["date"] = pd.to_datetime(
        working["date"],
        format="mixed",
        errors="raise",
    ).dt.date

    records: list[dict[str, Any]] = []

    for row in working.itertuples(index=False):
        theme_keywords = (
            None
            if pd.isna(row.theme_keywords)
            else str(row.theme_keywords).strip() or None
        )

        records.append(
            {
                "review_id": str(row.review_id),
                "bank_id": int(bank_ids[row.bank]),
                "review_text": str(row.review_text).strip(),
                "rating": int(row.rating),
                "review_date": row.date,
                "sentiment_label": str(
                    row.sentiment_label
                ).lower(),
                "sentiment_score": Decimal(
                    str(row.sentiment_score)
                ),
                "sentiment_polarity": Decimal(
                    str(row.sentiment_polarity)
                ),
                "model_label": str(
                    row.model_label
                ).lower(),
                "identified_theme": str(
                    row.identified_theme
                ).strip(),
                "theme_keywords": theme_keywords,
                "source": str(row.source).strip(),
            }
        )

    return records


def load_review_data(
    engine: Engine,
    data: pd.DataFrame,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """
    Upsert bank metadata and reviews in one database transaction.

    Any failure rolls back the complete loading operation.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    with engine.begin() as connection:
        bank_ids = upsert_banks(connection)
        records = prepare_review_records(
            data,
            bank_ids,
        )

        for start in range(0, len(records), chunk_size):
            end = min(start + chunk_size, len(records))
            connection.execute(
                REVIEW_UPSERT_QUERY,
                records[start:end],
            )
            print(
                f"Database load progress: {end}/{len(records)}"
            )

    return {
        "rows_processed": len(records),
        "banks_processed": len(bank_ids),
        "chunk_size": chunk_size,
        "bank_ids": bank_ids,
    }


def verify_loaded_data(
    engine: Engine,
) -> dict[str, Any]:
    """Execute database integrity and analytical checks."""

    bank_summary_query = text(
        """
        SELECT
            b.bank_name,
            COUNT(r.review_id) AS review_count,
            ROUND(AVG(r.rating), 2) AS average_rating,
            ROUND(
                AVG(r.sentiment_polarity),
                4
            ) AS mean_polarity,
            MIN(r.review_date) AS minimum_date,
            MAX(r.review_date) AS maximum_date
        FROM banks AS b
        LEFT JOIN reviews AS r
            ON b.bank_id = r.bank_id
        GROUP BY
            b.bank_id,
            b.bank_name
        ORDER BY b.bank_name;
        """
    )

    integrity_query = text(
        """
        SELECT
            COUNT(*) AS total_reviews,

            COUNT(*) FILTER (
                WHERE review_text IS NULL
                   OR LENGTH(TRIM(review_text)) = 0
            ) AS invalid_review_text,

            COUNT(*) FILTER (
                WHERE rating IS NULL
            ) AS missing_rating,

            COUNT(*) FILTER (
                WHERE review_date IS NULL
            ) AS missing_review_date,

            COUNT(*) FILTER (
                WHERE sentiment_label IS NULL
            ) AS missing_sentiment,

            COUNT(*) FILTER (
                WHERE identified_theme IS NULL
            ) AS missing_theme
        FROM reviews;
        """
    )

    orphan_query = text(
        """
        SELECT COUNT(*) AS orphan_reviews
        FROM reviews AS r
        LEFT JOIN banks AS b
            ON r.bank_id = b.bank_id
        WHERE b.bank_id IS NULL;
        """
    )

    duplicate_query = text(
        """
        SELECT COUNT(*) AS duplicate_review_ids
        FROM (
            SELECT review_id
            FROM reviews
            GROUP BY review_id
            HAVING COUNT(*) > 1
        ) AS duplicate_ids;
        """
    )

    with engine.connect() as connection:
        bank_summary = [
            dict(row)
            for row in connection.execute(
                bank_summary_query
            ).mappings()
        ]

        integrity = dict(
            connection.execute(
                integrity_query
            ).mappings().one()
        )

        orphan_reviews = int(
            connection.execute(
                orphan_query
            ).scalar_one()
        )

        duplicate_review_ids = int(
            connection.execute(
                duplicate_query
            ).scalar_one()
        )

    return {
        "bank_summary": bank_summary,
        "integrity": integrity,
        "orphan_reviews": orphan_reviews,
        "duplicate_review_ids": duplicate_review_ids,
    }