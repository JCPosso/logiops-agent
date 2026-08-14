# Evaluation

> Status: design phase — see `specs/2026-08-14-logiops-agent-design.md` for the full spec.

- **RAG:** Precision@K / Recall@K sobre un set de preguntas-respuesta
  armado a mano contra los documentos sintéticos.
- **SQL:** % de consultas que generan SQL válido y correcto (comparado
  contra el resultado esperado).
- **Agente:** tasa de acierto en la elección de herramienta (RAG vs SQL vs
  escalamiento) sobre un set de casos de prueba etiquetados.
- **Performance:** latencia y tokens/costo por consulta.

No se inventan métricas: si alguna no se puede medir formalmente, se
documenta cómo se probó el sistema en su lugar.
