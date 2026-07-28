"""Run the Task 1 Google Play scraping and preprocessing pipeline."""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.data_collection import BANK_APPS, collect_all_reviews
from src.preprocessing import clean_reviews

RAW_PATH = Path("data/raw/google_play_reviews_raw.csv")
CLEAN_PATH = Path("data/processed/google_play_reviews_clean.csv")
AUDIT_PATH = Path("data/processed/data_quality_summary.json")


def parse_arguments() -> argparse.Namespace:
    """Read command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Scrape and clean Ethiopian banking app reviews."
    )
    parser.add_argument(
        "--target-per-bank",
        type=int,
        default=450,
        help="Target number of reviews per bank.",
    )
    parser.add_argument(
        "--minimum-per-bank",
        type=int,
        default=400,
        help="Assignment minimum after cleaning.",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Google Play review language.",
    )
    parser.add_argument(
        "--country",
        default="et",
        help="Two-letter Google Play country code.",
    )
    return parser.parse_args()


def count_by_bank(data) -> dict[str, int]:
    """Return JSON-compatible review counts by bank."""

    return {
        str(bank): int(count)
        for bank, count in data["bank"].value_counts().items()
    }


def main() -> None:
    """Execute scraping, cleaning, saving, and quality reporting."""

    args = parse_arguments()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\nCollecting Google Play reviews...")
    raw_data = collect_all_reviews(
        target_per_bank=args.target_per_bank,
        language=args.language,
        country=args.country,
    )
    raw_data.to_csv(RAW_PATH, index=False, encoding="utf-8")

    clean_data, audit = clean_reviews(raw_data)
    clean_data.to_csv(CLEAN_PATH, index=False, encoding="utf-8")

    audit.update(
        {
            "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
            "language": args.language,
            "country": args.country,
            "target_per_bank": args.target_per_bank,
            "minimum_per_bank": args.minimum_per_bank,
            "raw_reviews_by_bank": count_by_bank(raw_data),
            "clean_reviews_by_bank": count_by_bank(clean_data),
            "minimum_date": (
                clean_data["date"].min() if not clean_data.empty else None
            ),
            "maximum_date": (
                clean_data["date"].max() if not clean_data.empty else None
            ),
            "configured_apps": BANK_APPS,
        }
    )

    with AUDIT_PATH.open("w", encoding="utf-8") as audit_file:
        json.dump(audit, audit_file, indent=4, ensure_ascii=False)

    print("\nTASK 1 DATA QUALITY SUMMARY")
    print("-" * 50)

    for key, value in audit.items():
        if key not in {"configured_apps"}:
            print(f"{key}: {value}")

    print("\nMinimum-review validation")
    print("-" * 50)

    clean_counts = count_by_bank(clean_data)
    all_banks_pass = True

    for bank in BANK_APPS:
        count = clean_counts.get(bank, 0)
        status = "PASS" if count >= args.minimum_per_bank else "LIMITATION"
        print(f"{bank}: {count} reviews [{status}]")

        if count < args.minimum_per_bank:
            all_banks_pass = False

    if not all_banks_pass:
        print(
            "\nOne or more apps returned fewer than the assignment minimum. "
            "Document this limitation in README.md."
        )

    print(f"\nRaw data saved locally to: {RAW_PATH}")
    print(f"Clean data saved locally to: {CLEAN_PATH}")
    print(f"Audit summary saved locally to: {AUDIT_PATH}")


if __name__ == "__main__":
    main()