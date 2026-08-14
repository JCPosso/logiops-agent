# Evaluation

> Status: implemented — see `specs/2026-08-14-logiops-agent-design.md` for the design history.

- **RAG:** Hit-rate@K (¿la fuente esperada aparece entre los K resultados?)
  sobre un set de preguntas-respuesta armado a mano contra los documentos
  sintéticos.
- **SQL:** % de consultas que generan SQL válido (pasa el validador de solo
  lectura) y correcto (contiene los términos esperados).
- **Agente:** tasa de acierto en la elección de herramienta (RAG vs SQL vs
  escalamiento) sobre un set de casos de prueba etiquetados.
- **Performance:** latencia y tokens/costo por consulta.

No se inventan métricas: si alguna no se puede medir formalmente, se
documenta cómo se probó el sistema en su lugar.

## Limitations

- La tasa de acierto en la elección de herramienta (tool-routing accuracy)
  no está implementada todavía — `eval/run_eval.py` solo cubre RAG y SQL.
- Las métricas de rendimiento (latencia y tokens/costo por consulta) no
  están implementadas todavía.
