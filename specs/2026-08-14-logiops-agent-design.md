# LogiOps Agent — Diseño

Spec del proyecto flagship del portafolio de IA, resultado de reemplazar los
ejemplos genéricos del `AI_PORTFOLIO_ROADMAP.md` (RAGForge, AI Data Analyst,
Customer Support Agent) por un único sistema profundo anclado en un dominio
real del autor: retail, transporte e inventario.

Este documento cubre **solo el flagship**. Los otros dos proyectos del
portafolio decidido —Research Agent y Coding Assistant— se mantienen tal
como están definidos en `AI_PORTFOLIO_ROADMAP.md` (Proyecto 2 y Proyecto 4),
sin cambios de dominio, ya que ambos son agnósticos al negocio.

---

## 1. Problema

Un operador de retail/transporte necesita responder preguntas que mezclan
**dos mundos que normalmente están separados**: documentación operativa
(políticas, SLAs de transportistas, manuales de excepciones) y datos
transaccionales en vivo (pedidos, envíos, inventario). Hoy responder algo
como "¿por qué el pedido #4521 está retrasado y qué dice el SLA del
transportista?" requiere que una persona consulte un sistema y un documento
por separado, y combine la respuesta manualmente.

## 2. Solución

Un agente conversacional (LogiOps Agent) que decide, pregunta por pregunta,
qué fuente(s) consultar —documentos vía RAG, base de datos vía SQL, o
escalar a un humano— y sintetiza una respuesta única con las fuentes
citadas (documento + fila de base de datos).

## 3. Arquitectura

```
Usuario (Streamlit UI)
        │
        ▼
LangGraph Agent (orquestador)
        │
        ├── RAG Tool ──────► Vector DB (Pinecone / Chroma local)
        │                        │
        │                    Documentos: SLAs de transportistas,
        │                    políticas de devolución/inventario,
        │                    manual de manejo de excepciones
        │
        ├── SQL Tool ──────► PostgreSQL
        │                        │
        │                    Pedidos / Envíos / Inventario /
        │                    Transportistas / Almacenes
        │
        └── Escalation Tool ──► Log de "ticket" simulado
                                 (cuando confianza < umbral o el
                                 caso requiere acción humana)
        │
        ▼
OpenRouter (LLM, modelos free) → Respuesta con fuentes citadas
```

FastAPI expone el agente como servicio; Streamlit consume ese servicio como
cliente de demo.

## 4. Componentes

- **Agent Orchestrator (LangGraph):** decide qué herramienta(s) invocar,
  mantiene el estado de la conversación (memoria de turnos sobre el mismo
  pedido) y ensambla la respuesta final.
- **RAG Tool:** chunking + embeddings (Sentence Transformers) + búsqueda
  vectorial sobre los documentos operativos.
- **SQL Tool:** traduce la pregunta a SQL sobre el esquema logístico, valida
  la query antes de ejecutarla (solo `SELECT`, sin mutaciones) y devuelve
  resultados tabulares.
- **Escalation Tool:** no ejecuta ninguna acción real; registra un "ticket"
  simulado cuando la confianza de la respuesta es baja o el caso lo requiere
  (p. ej. reclamo de cliente, pérdida de mercancía).
- **Streamlit UI:** interfaz de chat que muestra la respuesta, las fuentes
  citadas (documento y/o fila de BD) y gráficos básicos (p. ej. estado de
  envíos por transportista) cuando la respuesta lo amerita.

Cada componente se prueba de forma independiente antes de integrarse al
agente (el RAG Tool y el SQL Tool exponen una interfaz simple de
pregunta → respuesta que no depende del orquestador).

## 5. Modelo de datos (sintético)

Generado con un script Python + Faker, una sola vez, con incidencias y
retrasos intencionales para que existan casos interesantes que responder.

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

## 6. Documentos (sintéticos, para RAG)

- Políticas de devolución y garantías por categoría de producto.
- SLA de cada transportista (tiempos de entrega, protocolo ante
  retraso/pérdida).
- Manual interno de manejo de excepciones (pedido dañado, stock
  insuficiente, etc.).

## 7. Stack tecnológico

```
Python · FastAPI
LangGraph        (orquestación del agente)
LangChain        (pipeline RAG)
Sentence Transformers (embeddings)
Pinecone o Chroma local (vector DB)
PostgreSQL       (datos transaccionales)
OpenRouter       (LLM, modelos free)
Streamlit        (UI de demo)
Docker           (Postgres + app)
```

Todos los proveedores externos (LLM, vector DB) quedan detrás de una
interfaz propia para poder cambiarlos si su free tier cambia de condiciones.

## 8. Funcionalidades

- Ingesta de documentos → chunking → embeddings → vector DB.
- NL → SQL sobre el esquema logístico, con validación antes de ejecutar.
- Tool routing: el agente decide si necesita RAG, SQL, ambos, o escalar.
- Citación de fuentes (documento + tabla/fila de BD) en cada respuesta.
- Detección de baja confianza → escalamiento simulado.
- Memoria conversacional multi-turno sobre el mismo pedido/caso.
- UI Streamlit con chat, fuentes citadas y gráficos básicos.

## 9. Evaluación

- **RAG:** Precision@K / Recall@K sobre un set de preguntas-respuesta
  armado a mano contra los documentos sintéticos.
- **SQL:** % de consultas que generan SQL válido y correcto (comparado
  contra el resultado esperado).
- **Agente:** tasa de acierto en la elección de herramienta (RAG vs SQL vs
  escalamiento) sobre un set de casos de prueba etiquetados.
- **Performance:** latencia y tokens/costo por consulta.

No se inventan métricas: si alguna no se puede medir formalmente, se
documenta en el README cómo se probó el sistema en su lugar.

## 10. Limitaciones conocidas

- Los datos y documentos son sintéticos; el sistema no se ha validado
  contra datos reales de producción.
- El escalamiento a humano es simulado (log), no se integra con un sistema
  de tickets real.
- Los free tiers de LLM/vector DB usados en la demo no están pensados para
  carga de producción (ver `AI_PORTFOLIO_ROADMAP.md` → Estrategia de costes).

## 11. Próximas mejoras (fuera de alcance de este spec)

- Integración con un sistema de tickets real (Zendesk, Jira Service Desk).
- Autenticación de usuarios y roles.
- Observabilidad (tracing de decisiones del agente).

## 12. Alcance de este spec

Este documento cubre el diseño del LogiOps Agent únicamente. El siguiente
paso es un plan de implementación (vía la skill `writing-plans`) que
desglose este diseño en tareas concretas.
