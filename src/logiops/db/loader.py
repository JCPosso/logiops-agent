from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from logiops.db.schema import TABLES, metadata


def get_engine(database_url: str) -> Engine:
    return create_engine(database_url)


def init_schema(engine: Engine) -> None:
    metadata.create_all(engine)


def load_dataset(engine: Engine, dataset: dict) -> None:
    with engine.begin() as conn:
        for table_name, table in TABLES.items():
            rows = dataset.get(table_name, [])
            if rows:
                conn.execute(table.insert(), rows)
