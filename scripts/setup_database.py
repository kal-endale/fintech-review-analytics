"""Test the PostgreSQL connection and apply the Task 3 schema."""

from src.database import (
    apply_schema,
    create_database_engine,
    list_public_relations,
    test_database_connection,
)


def main() -> None:
    """Connect to PostgreSQL and create the required schema."""

    print("Connecting to PostgreSQL...")

    engine = create_database_engine()
    connection_details = test_database_connection(engine)

    print("\nDATABASE CONNECTION")
    print("-" * 70)
    print(
        f"Database: {connection_details['database_name']}"
    )
    print(
        f"User: {connection_details['database_user']}"
    )
    print(
        f"Schema: {connection_details['database_schema']}"
    )
    print(
        "Version: "
        f"{connection_details['postgres_version']}"
    )

    print("\nApplying database/schema.sql...")
    apply_schema(engine)

    print("Schema applied successfully.")

    relations = list_public_relations(engine)

    print("\nPUBLIC DATABASE RELATIONS")
    print("-" * 70)

    for relation in relations:
        print(
            f"{relation['relation_type']}: "
            f"{relation['relation_name']}"
        )

    expected_relations = {
        "banks",
        "reviews",
        "review_analytics",
        "bank_review_summary",
    }
    actual_relations = {
        relation["relation_name"]
        for relation in relations
    }

    missing_relations = (
        expected_relations.difference(actual_relations)
    )

    if missing_relations:
        raise RuntimeError(
            f"Missing database relations: "
            f"{sorted(missing_relations)}"
        )

    print("\nTask 3 database schema validation passed.")

    engine.dispose()


if __name__ == "__main__":
    main()