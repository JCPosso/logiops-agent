from sqlalchemy import select

from logiops.data.generate_synthetic import generate_dataset
from logiops.db.loader import get_engine, init_schema, load_dataset
from logiops.db.schema import TABLES


def test_init_schema_creates_all_tables():
    engine = get_engine("sqlite:///:memory:")
    init_schema(engine)
    with engine.connect() as conn:
        for table in TABLES.values():
            result = conn.execute(select(table))
            assert result.fetchall() == []


def test_load_dataset_inserts_rows():
    engine = get_engine("sqlite:///:memory:")
    init_schema(engine)
    dataset = generate_dataset(seed=3, num_customers=10, num_orders=20, num_skus=5)
    load_dataset(engine, dataset)

    with engine.connect() as conn:
        customers_rows = conn.execute(select(TABLES["customers"])).fetchall()
        orders_rows = conn.execute(select(TABLES["orders"])).fetchall()

    assert len(customers_rows) == 10
    assert len(orders_rows) == 20
