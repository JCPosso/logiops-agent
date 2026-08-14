# SQL Tool

> Status: implemented — see `specs/2026-08-14-logiops-agent-design.md` for the design history.

Traduce la pregunta del usuario a SQL sobre el esquema logístico
(`customers`, `warehouses`, `inventory`, `carriers`, `orders`,
`order_items`, `shipments`) en PostgreSQL. Valida que la query sea de solo
lectura (`SELECT`) antes de ejecutarla y devuelve resultados tabulares al
orquestador.

Ver esquema completo en `../data-model.md`.
