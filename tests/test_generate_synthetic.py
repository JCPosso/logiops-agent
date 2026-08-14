import pytest

from logiops.data.generate_synthetic import generate_dataset


def test_generate_dataset_counts():
    data = generate_dataset(seed=1, num_customers=20, num_orders=50, num_skus=10)
    assert len(data["customers"]) == 20
    assert len(data["inventory"]) == 10
    assert len(data["orders"]) == 50
    assert len(data["carriers"]) == 5
    assert len(data["warehouses"]) == 3


def test_generate_dataset_has_low_stock_items():
    data = generate_dataset(seed=1, num_skus=50)
    low_stock = [row for row in data["inventory"] if row["stock"] < row["stock_minimo"]]
    assert len(low_stock) > 0


def test_generate_dataset_has_shipment_incidents():
    data = generate_dataset(seed=1, num_orders=200)
    incidents = [s for s in data["shipments"] if s["incidencia"] is not None]
    assert len(incidents) > 0


def test_generate_dataset_is_deterministic():
    data_a = generate_dataset(seed=7, num_orders=30)
    data_b = generate_dataset(seed=7, num_orders=30)
    for table in (
        "customers",
        "warehouses",
        "inventory",
        "carriers",
        "orders",
        "order_items",
        "shipments",
    ):
        assert data_a[table] == data_b[table]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_customers": 0},
        {"num_orders": 0},
        {"num_skus": 0},
    ],
)
def test_generate_dataset_rejects_non_positive_counts(kwargs):
    with pytest.raises(ValueError):
        generate_dataset(**kwargs)


def test_generate_dataset_shipments_mostly_match_carrier_coverage():
    data = generate_dataset(seed=1, num_orders=200)
    customer_city_by_id = {c["id"]: c["ciudad"] for c in data["customers"]}
    order_customer_by_id = {o["id"]: o["customer_id"] for o in data["orders"]}
    carrier_zone_by_id = {c["id"]: c["zona_cobertura"] for c in data["carriers"]}

    assert data["shipments"], "expected at least one shipment for this seed/order count"

    matches = 0
    for shipment in data["shipments"]:
        customer_id = order_customer_by_id[shipment["order_id"]]
        customer_city = customer_city_by_id[customer_id]
        carrier_zone = carrier_zone_by_id[shipment["carrier_id"]]
        if carrier_zone == customer_city:
            matches += 1

    ratio = matches / len(data["shipments"])
    assert ratio >= 0.9


def test_generate_dataset_inventory_has_unit_price():
    data = generate_dataset(seed=1, num_skus=10)
    for row in data["inventory"]:
        assert row["precio_unitario"] > 0


def test_generate_dataset_order_total_matches_items_and_prices():
    data = generate_dataset(seed=1, num_customers=20, num_orders=50, num_skus=10)
    price_by_sku = {row["sku"]: row["precio_unitario"] for row in data["inventory"]}
    items_by_order = {}
    for item in data["order_items"]:
        items_by_order.setdefault(item["order_id"], []).append(item)

    for order in data["orders"]:
        expected_total = round(
            sum(
                price_by_sku[item["sku"]] * item["cantidad"]
                for item in items_by_order.get(order["id"], [])
            ),
            2,
        )
        assert order["total"] == expected_total
