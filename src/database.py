"""PostgreSQL connection and schema-management utilities."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import URL, Engine, create_engine, text

DEFAULT_SCHEMA_PATH = Path("database/schema.sql")


def create_database_engine() -> Engine:
    """Create a credential-safe SQLAlchemy PostgreSQL engine."""

    load_dotenv()

    required_variables = [
        "DB_HOST",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD",
    ]

    missing_variables = [
        variable
        for variable in required_variables
        if not os.getenv(variable)
    ]

    if missing_variables:
        raise EnvironmentError(
            "Missing database environment variables: "
            f"{missing_variables}. Check the local .env file."
        )

    database_url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.environ["DB_NAME"],
    )

    return create_engine(
        database_url,
        pool_pre_ping=True,
        future=True,
    )


def test_database_connection(
    engine: Engine,
) -> dict[str, Any]:
    """Return current database connection information."""

    query = text(
        """
        SELECT
            CURRENT_DATABASE() AS database_name,
            CURRENT_USER AS database_user,
            CURRENT_SCHEMA() AS database_schema,
            VERSION() AS postgres_version;
        """
    )

    with engine.connect() as connection:
        result = connection.execute(query).mappings().one()

    return dict(result)


def apply_schema(
    engine: Engine,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> None:
    """Execute the complete PostgreSQL schema in one transaction."""

    if not schema_path.exists():
        raise FileNotFoundError(
            f"Schema file not found: {schema_path}"
        )

    schema_sql = schema_path.read_text(encoding="utf-8")

    raw_connection = engine.raw_connection()

    try:
        cursor = raw_connection.cursor()
        cursor.execute(schema_sql)
        raw_connection.commit()
        cursor.close()
    except Exception:
        raw_connection.rollback()
        raise
    finally:
        raw_connection.close()


def list_public_relations(
    engine: Engine,
) -> list[dict[str, str]]:
    """List public tables and views."""

    query = text(
        """
        SELECT
            table_name AS relation_name,
            table_type AS relation_type
        FROM information_schema.tables
        WHERE table_schema = 'public'

        UNION ALL

        SELECT
            table_name AS relation_name,
            'VIEW' AS relation_type
        FROM information_schema.views
        WHERE table_schema = 'public'

        ORDER BY relation_type, relation_name;
        """
    )

    with engine.connect() as connection:
        rows = connection.execute(query).mappings().all()

    return [dict(row) for row in rows]