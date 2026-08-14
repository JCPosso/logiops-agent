from sqlalchemy import Column, Float, ForeignKey, Integer, MetaData, String, Table

metadata = MetaData()

customers = Table(
    "customers", metadata,
    Column("id", Integer, primary_key=True),
    Column("nombre", String, nullable=False),
    Column("ciudad", String, nullable=False),
    Column("tipo_cliente", String, nullable=False),
)

warehouses = Table(
    "warehouses", metadata,
    Column("id", Integer, primary_key=True),
    Column("nombre", String, nullable=False),
    Column("ciudad", String, nullable=False),
    Column("capacidad", Integer, nullable=False),
)

inventory = Table(
    "inventory", metadata,
    Column("id", Integer, primary_key=True),
    Column("warehouse_id", Integer, ForeignKey("warehouses.id"), nullable=False),
    Column("sku", String, nullable=False),
    Column("producto", String, nullable=False),
    Column("stock", Integer, nullable=False),
    Column("stock_minimo", Integer, nullable=False),
    Column("precio_unitario", Float, nullable=False),
)

carriers = Table(
    "carriers", metadata,
    Column("id", Integer, primary_key=True),
    Column("nombre", String, nullable=False),
    Column("zona_cobertura", String, nullable=False),
    Column("sla_horas_entrega", Integer, nullable=False),
)

orders = Table(
    "orders", metadata,
    Column("id", Integer, primary_key=True),
    Column("customer_id", Integer, ForeignKey("customers.id"), nullable=False),
    Column("fecha", String, nullable=False),
    Column("estado", String, nullable=False),
    Column("total", Float, nullable=False),
)

order_items = Table(
    "order_items", metadata,
    Column("id", Integer, primary_key=True),
    Column("order_id", Integer, ForeignKey("orders.id"), nullable=False),
    Column("sku", String, nullable=False),
    Column("cantidad", Integer, nullable=False),
)

shipments = Table(
    "shipments", metadata,
    Column("id", Integer, primary_key=True),
    Column("order_id", Integer, ForeignKey("orders.id"), nullable=False),
    Column("carrier_id", Integer, ForeignKey("carriers.id"), nullable=False),
    Column("warehouse_id", Integer, ForeignKey("warehouses.id"), nullable=False),
    Column("estado", String, nullable=False),
    Column("fecha_despacho", String, nullable=False),
    Column("fecha_estimada", String, nullable=False),
    Column("fecha_real", String, nullable=True),
    Column("incidencia", String, nullable=True),
)

TABLES = {
    "customers": customers,
    "warehouses": warehouses,
    "inventory": inventory,
    "carriers": carriers,
    "orders": orders,
    "order_items": order_items,
    "shipments": shipments,
}
