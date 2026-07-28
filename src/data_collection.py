"""Google Play Store review collection functions."""

import logging
import time
from typing import Any

import pandas as pd
from google_play_scraper import Sort, reviews

LOGGER = logging.getLogger(__name__)

BANK_APPS = {
    "Commercial Bank of Ethiopia": {
        "app_id": "com.combanketh.mobilebanking",
        "app_name": "CBE Mobile Banking",
    },
    "Bank of Abyssinia": {
        "app_id": "com.boa.boaMobileBanking",
        "app_name": "BoA Mobile",
    },
    "Dashen Bank": {
        "app_id": "com.dashen.dashensuperapp",
        "app_name": "Dashen Bank Super App",
    },
}

RAW_COLUMNS = [
    "review_id",
    "review",
    "rating",
    "date",
    "bank",
    "app_name",
    "app_id",
    "source",
]


def fetch_bank_reviews(
    bank: str,
    app_id: str,
    app_name: str,
    target_count: int = 450,
    language: str = "en",
    country: str = "et",
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Collect reviews for one bank using continuation-token pagination."""

    collected: dict[str, dict[str, Any]] = {}
    continuation_token = None

    while len(collected) < target_count:
        page_size = min(200, target_count - len(collected))

        for attempt in range(1, max_retries + 1):
            try:
                result, next_token = reviews(
                    app_id,
                    lang=language,
                    country=country,
                    sort=Sort.NEWEST,
                    count=page_size,
                    continuation_token=continuation_token,
                )
                break
            except Exception as error:
                if attempt == max_retries:
                    raise RuntimeError(
                        f"Failed to scrape {bank} after {max_retries} attempts."
                    ) from error

                wait_seconds = 2 ** (attempt - 1)
                LOGGER.warning(
                    "Attempt %s failed for %s. Retrying in %s seconds.",
                    attempt,
                    bank,
                    wait_seconds,
                )
                time.sleep(wait_seconds)

        if not result:
            LOGGER.warning("No additional reviews returned for %s.", bank)
            break

        for item in result:
            review_date = item.get("at")
            if hasattr(review_date, "isoformat"):
                review_date = review_date.isoformat()

            review_id = item.get("reviewId")
            fallback_id = (
                f"{bank}|{item.get('content', '')}|{review_date}"
            )
            unique_id = str(review_id or fallback_id)

            collected[unique_id] = {
                "review_id": review_id,
                "review": item.get("content"),
                "rating": item.get("score"),
                "date": review_date,
                "bank": bank,
                "app_name": app_name,
                "app_id": app_id,
                "source": "Google Play",
            }

        LOGGER.info(
            "%s: %s/%s unique reviews collected.",
            bank,
            len(collected),
            target_count,
        )

        continuation_token = next_token
        if continuation_token is None:
            LOGGER.warning(
                "%s returned only %s unique reviews.",
                bank,
                len(collected),
            )
            break

    return list(collected.values())[:target_count]


def collect_all_reviews(
    target_per_bank: int = 450,
    language: str = "en",
    country: str = "et",
) -> pd.DataFrame:
    """Collect Google Play reviews for all configured banks."""

    all_reviews: list[dict[str, Any]] = []

    for bank, app_details in BANK_APPS.items():
        bank_reviews = fetch_bank_reviews(
            bank=bank,
            app_id=app_details["app_id"],
            app_name=app_details["app_name"],
            target_count=target_per_bank,
            language=language,
            country=country,
        )
        all_reviews.extend(bank_reviews)

    return pd.DataFrame(all_reviews, columns=RAW_COLUMNS)