"""Load the Task 2 review analysis into PostgreSQL."""

import argparse
from pathlib import Path

import pandas as pd

from src.database import (
    create_database_engine,
    test_database_connection,
)
from src.database_loader import (
    load_review_data,
    validate_analysis_data,
    verify_loaded_data,
)

DEFAULT_INPUT = Path(
    "data/processed/review_analysis.csv"
)


def parse_arguments() -> argparse.Namespace:
    """Read loader configuration."""

    parser = argparse.ArgumentParser(
        description="Load processed reviews into PostgreSQL."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Task 2 review-analysis CSV.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Reviews inserted per database batch.",
    )

    return parser.parse_args()


def main() -> None:
    """Validate, load, and verify review data."""

    args = parse_arguments()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Analysis file not found: {args.input}"
        )

    print(f"Loading analysis file: {args.input}")

    analysis_data = pd.read_csv(args.input)
    validate_analysis_data(analysis_data)

    print(
        f"Analysis records validated: "
        f"{len(analysis_data):,}"
    )

    engine = create_database_engine()
    connection_details = test_database_connection(engine)

    print(
        "Connected to database: "
        f"{connection_details['database_name']}"
    )

    load_summary = load_review_data(
        engine,
        analysis_data,
        chunk_size=args.chunk_size,
    )

    verification = verify_loaded_data(engine)

    print("\nDATABASE LOAD SUMMARY")
    print("-" * 78)
    print(
        f"Rows processed: "
        f"{load_summary['rows_processed']:,}"
    )
    print(
        f"Banks processed: "
        f"{load_summary['banks_processed']}"
    )
    print(
        f"Chunk size: "
        f"{load_summary['chunk_size']}"
    )

    print("\nREVIEWS BY BANK")
    print("-" * 78)
    print(
        f"{'Bank':<36}"
        f"{'Reviews':>10}"
        f"{'Avg Rating':>14}"
        f"{'Polarity':>12}"
    )

    for row in verification["bank_summary"]:
        print(
            f"{row['bank_name']:<36}"
            f"{int(row['review_count']):>10,}"
            f"{float(row['average_rating']):>14.2f}"
            f"{float(row['mean_polarity']):>12.4f}"
        )

    integrity = verification["integrity"]

    print("\nDATABASE INTEGRITY")
    print("-" * 78)

    for metric, value in integrity.items():
        print(f"{metric}: {value}")

    print(
        "orphan_reviews: "
        f"{verification['orphan_reviews']}"
    )
    print(
        "duplicate_review_ids: "
        f"{verification['duplicate_review_ids']}"
    )

    expected_minimum = len(analysis_data)

    if int(integrity["total_reviews"]) < expected_minimum:
        raise RuntimeError(
            "Database contains fewer reviews than the input."
        )

    integrity_failures = [
        int(integrity["invalid_review_text"]),
        int(integrity["missing_rating"]),
        int(integrity["missing_review_date"]),
        int(integrity["missing_sentiment"]),
        int(integrity["missing_theme"]),
        verification["orphan_reviews"],
        verification["duplicate_review_ids"],
    ]

    if any(integrity_failures):
        raise RuntimeError(
            "Database integrity validation failed."
        )

    print("\nTask 3 database load validation passed.")

    engine.dispose()


if __name__ == "__main__":
    main()