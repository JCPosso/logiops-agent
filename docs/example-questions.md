# Preguntas de ejemplo

Preguntas para probar LogiOps Agent en `http://localhost:8501`, organizadas por
la herramienta que deberían activar. Las marcadas con ✅ fueron probadas en
vivo durante el desarrollo; el resto son válidas según los documentos y el
esquema de datos, pero no se probaron una por una.

## RAG — políticas y SLAs (documentos)

- ✅ ¿Cuál es el SLA de entrega de TransAndes?
- ✅ ¿Cuántos días tengo para devolver un producto de electrónica?
- ✅ ¿Qué debo hacer si un pedido llega dañado?
- ¿Cuál es la garantía de un producto de la categoría Hogar?
- ¿Qué transportista cubre Barranquilla y qué pasa si pierde un pedido?
- ¿Puedo devolver una prenda de ropa sin las etiquetas originales?
- ¿Qué pasa si no hay stock disponible al momento de despachar un pedido?
- ¿Cuál transportista ofrece reembolso parcial si pierde un pedido?
- ¿Se pueden devolver juguetes usados?

## SQL — datos de pedidos, inventario y transportistas

- ✅ ¿Cuántos pedidos hay registrados en total?
- ✅ ¿Qué SKUs están por debajo del stock mínimo en el almacén de Bogotá?
- ✅ ¿Qué transportistas cubren Cali?
- ¿Cuál es el pedido con el total más alto?
- ¿Cuántos envíos están en estado "retrasado"?
- ¿Cuál es la capacidad del almacén de Medellín?
- ¿Cuántos clientes son de tipo "empresa"?
- ¿Cuál es el precio unitario promedio del inventario?
- ¿Cuántos pedidos tiene el cliente con id 1?

## Combinadas — RAG + SQL (el caso de uso principal del proyecto)

- ¿Por qué está retrasado el pedido #4521 y qué dice el SLA del transportista?
  *(cambia el número por uno real — pregunta primero "¿qué pedidos están
  retrasados?" para obtener un id válido)*
- Un cliente reclama que un envío de TransAndes llegó tarde, ¿qué le
  corresponde según el SLA?
- ¿Qué debo hacer con un pedido de LogiCol que lleva más de un día de retraso?

## Memoria multi-turno

Prueba dos mensajes seguidos, sin repetir el contexto en el segundo:

1. *"¿Cuál es el SLA de TransAndes?"*
2. *"¿y qué pasa si se retrasa?"*

## Escalamiento a humano

- Quiero un reembolso urgente, esto es inaceptable.
- Tengo un reclamo grave sobre un cobro incorrecto en mi pedido.
- *(También puede escalar automáticamente si la respuesta de RAG tiene baja
  confianza, sin que lo pidas explícitamente.)*

## Notas

- Hazlas **en español** — el proyecto está diseñado end-to-end en español
  (documentos, datos, prompts); preguntas en inglés pueden degradar la
  búsqueda semántica del RAG (ver `docs/evaluation.md`).
- Las respuestas citan sus fuentes al final (`Fuentes: ...`) — documento(s)
  y/o `database`.
- Si una pregunta demora la primera vez, es porque Ollama está cargando el
  modelo en memoria; las siguientes son más rápidas (~2-3s).
