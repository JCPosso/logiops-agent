# SQL Tool

> Status: implemented — see `specs/2026-08-14-logiops-agent-design.md` for the design history.

Traduce la pregunta del usuario a SQL sobre el esquema logístico
(`customers`, `warehouses`, `inventory`, `carriers`, `orders`,
`order_items`, `shipments`) en PostgreSQL. Valida que la query sea de solo
lectura (`SELECT`) antes de ejecutarla y devuelve resultados tabulares al
orquestador.

La validación por regex (`is_select_only`) es un filtro best-effort, no una
garantía completa; la barrera de seguridad real contra escrituras en
PostgreSQL es la transacción de solo lectura (`postgresql_readonly=True`)
que abre `SqlTool.run` a nivel de protocolo, la cual PostgreSQL respeta sin
importar cómo esté disfrazada la query.

Ver esquema completo en `../data-model.md`.
