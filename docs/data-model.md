# Data Model

> Status: implemented — see `specs/2026-08-14-logiops-agent-design.md` for the design history.

Datos sintéticos (Python + Faker), generados una sola vez con incidencias y
retrasos intencionales.

```
customers   (id, nombre, ciudad, tipo_cliente)
warehouses  (id, nombre, ciudad, capacidad)
inventory   (id, warehouse_id, sku, producto, stock, stock_minimo, precio_unitario)
carriers    (id, nombre, zona_cobertura, sla_horas_entrega)
orders      (id, customer_id, fecha, estado, total)
order_items (id, order_id, sku, cantidad)
shipments   (id, order_id, carrier_id, warehouse_id, estado,
             fecha_despacho, fecha_estimada, fecha_real, incidencia)
```

Volumen sugerido: ~500 pedidos, ~50 SKUs, 5 transportistas, 3 almacenes.

## Documentos (RAG)

- Políticas de devolución y garantías por categoría de producto.
- SLA de cada transportista (tiempos de entrega, protocolo ante
  retraso/pérdida).
- Manual interno de manejo de excepciones.
