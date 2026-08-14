# eval/dataset.py
RAG_EVAL_SET = [
    {
        "question": "¿Cuál es el SLA de entrega de TransAndes?",
        "expected_source": "sla_transportistas.md",
    },
    {
        "question": "¿Cuántos días tengo para devolver un producto de electrónica?",
        "expected_source": "politicas_devolucion.md",
    },
    {
        "question": "¿Qué debo hacer si un pedido llega dañado?",
        "expected_source": "manual_excepciones.md",
    },
]

SQL_EVAL_SET = [
    {
        "question": "¿Cuántos clientes hay registrados?",
        "expected_sql_contains": ["count", "customers"],
    },
    {
        "question": "¿Qué transportistas cubren Bogotá?",
        "expected_sql_contains": ["carriers", "bogot"],
    },
]
