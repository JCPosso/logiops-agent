# RAG Tool

> Status: implemented — see `specs/2026-08-14-logiops-agent-design.md` for the design history.

Busca en la base vectorial (Pinecone o Chroma local) sobre documentos
operativos sintéticos: SLAs de transportistas, políticas de devolución y
manual de manejo de excepciones. Devuelve los fragmentos relevantes con su
fuente para que el orquestador los cite en la respuesta.

Pipeline: ingesta → chunking → embeddings (Sentence Transformers) → índice
vectorial → búsqueda por similitud.
