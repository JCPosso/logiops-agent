from __future__ import annotations

import random
from datetime import timedelta

from faker import Faker

CITIES = ["Bogotá", "Medellín", "Cali", "Barranquilla", "Bucaramanga"]
PRODUCT_CATEGORIES = ["Electrónica", "Hogar", "Ropa", "Deportes", "Juguetes"]
CARRIERS = [
    {"nombre": "TransAndes", "zona_cobertura": "Bogotá", "sla_horas_entrega": 24},
    {"nombre": "RapidoYa", "zona_cobertura": "Medellín", "sla_horas_entrega": 48},
    {"nombre": "CargoExpress", "zona_cobertura": "Cali", "sla_horas_entrega": 72},
    {"nombre": "LogiCol", "zona_cobertura": "Barranquilla", "sla_horas_entrega": 48},
    {"nombre": "FlechaSur", "zona_cobertura": "Bucaramanga", "sla_horas_entrega": 72},
]
ORDER_STATUSES = ["pendiente", "en_proceso", "enviado", "entregado", "cancelado"]


def _carrier_for_city(carriers: list[dict], city: str) -> dict:
    matching = [c for c in carriers if c["zona_cobertura"] == city]
    return random.choice(matching) if matching else random.choice(carriers)


def generate_dataset(
    seed: int = 42,
    num_customers: int = 200,
    num_orders: int = 500,
    num_skus: int = 50,
) -> dict:
    if num_customers < 1:
        raise ValueError("num_customers must be at least 1")
    if num_orders < 1:
        raise ValueError("num_orders must be at least 1")
    if num_skus < 1:
        raise ValueError("num_skus must be at least 1")

    Faker.seed(seed)
    random.seed(seed)
    fake = Faker("es_CO")

    customers = [
        {
            "id": i,
            "nombre": fake.name(),
            "ciudad": random.choice(CITIES),
            "tipo_cliente": random.choice(["individual", "empresa"]),
        }
        for i in range(1, num_customers + 1)
    ]

    warehouses = [
        {"id": i, "nombre": f"Bodega {city}", "ciudad": city, "capacidad": random.randint(5000, 20000)}
        for i, city in enumerate(CITIES[:3], start=1)
    ]

    inventory = []
    for i in range(1, num_skus + 1):
        warehouse_id = random.choice(warehouses)["id"]
        stock_minimo = random.randint(10, 50)
        if random.random() < 0.15:
            stock = random.randint(0, stock_minimo - 1)
        else:
            stock = random.randint(stock_minimo, stock_minimo * 10)
        inventory.append(
            {
                "id": i,
                "warehouse_id": warehouse_id,
                "sku": f"SKU-{i:04d}",
                "producto": f"{random.choice(PRODUCT_CATEGORIES)} {fake.word().capitalize()}",
                "stock": stock,
                "stock_minimo": stock_minimo,
                "precio_unitario": round(random.uniform(10000, 300000), 2),
            }
        )

    carriers = [
        {
            "id": i,
            "nombre": c["nombre"],
            "zona_cobertura": c["zona_cobertura"],
            "sla_horas_entrega": c["sla_horas_entrega"],
        }
        for i, c in enumerate(CARRIERS, start=1)
    ]

    orders = []
    order_items = []
    shipments = []
    item_id = 1
    for order_id in range(1, num_orders + 1):
        customer = random.choice(customers)
        order_date = fake.date_time_between(start_date="-90d", end_date="now")
        status = random.choice(ORDER_STATUSES)
        orders.append(
            {
                "id": order_id,
                "customer_id": customer["id"],
                "fecha": order_date.isoformat(),
                "estado": status,
                "total": 0.0,
            }
        )

        total = 0.0
        for _ in range(random.randint(1, 4)):
            sku_row = random.choice(inventory)
            cantidad = random.randint(1, 5)
            total += sku_row["precio_unitario"] * cantidad
            order_items.append(
                {"id": item_id, "order_id": order_id, "sku": sku_row["sku"], "cantidad": cantidad}
            )
            item_id += 1
        orders[-1]["total"] = round(total, 2)

        if status in ("enviado", "entregado"):
            carrier = _carrier_for_city(carriers, customer["ciudad"])
            warehouse = random.choice(warehouses)
            dispatch = order_date + timedelta(hours=random.randint(1, 12))
            estimated = dispatch + timedelta(hours=carrier["sla_horas_entrega"])

            roll = random.random()
            if roll < 0.15:
                shipment_status = "retrasado"
                actual = estimated + timedelta(hours=random.randint(6, 48))
                incidencia = "retraso en tránsito"
            elif roll < 0.20:
                shipment_status = "perdido"
                actual = None
                incidencia = "mercancía extraviada"
            elif status == "entregado":
                shipment_status = "entregado"
                actual = estimated - timedelta(hours=random.randint(0, 5))
                incidencia = None
            else:
                shipment_status = "en_transito"
                actual = None
                incidencia = None

            shipments.append(
                {
                    "id": order_id,
                    "order_id": order_id,
                    "carrier_id": carrier["id"],
                    "warehouse_id": warehouse["id"],
                    "estado": shipment_status,
                    "fecha_despacho": dispatch.isoformat(),
                    "fecha_estimada": estimated.isoformat(),
                    "fecha_real": actual.isoformat() if actual else None,
                    "incidencia": incidencia,
                }
            )

    return {
        "customers": customers,
        "warehouses": warehouses,
        "inventory": inventory,
        "carriers": carriers,
        "orders": orders,
        "order_items": order_items,
        "shipments": shipments,
    }
