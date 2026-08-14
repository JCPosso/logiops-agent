# Manual de Manejo de Excepciones

## Pedido dañado en tránsito
1. Confirmar el daño con foto enviada por el cliente.
2. Verificar el estado del envío en el sistema de logística.
3. Ofrecer reposición inmediata sin costo, sin esperar la devolución del
   producto dañado.
4. Si no hay stock disponible, ofrecer reembolso total.

## Stock insuficiente al momento del despacho
1. Verificar el stock real en el almacén antes de confirmar el pedido.
2. Si el stock es insuficiente, notificar al cliente en menos de 4 horas.
3. Ofrecer producto sustituto equivalente o cancelación con reembolso
   inmediato.

## Pedido no recibido dentro del SLA
1. Consultar el SLA del transportista correspondiente.
2. Si el retraso supera el umbral definido en el SLA, aplicar el
   protocolo de compensación de ese transportista.
3. Si el cliente reporta pérdida total, escalar el caso a soporte humano.

## Reclamo de cliente sobre cobro incorrecto
1. Verificar el total del pedido contra los ítems facturados.
2. Si hay discrepancia, escalar a soporte humano — no se procesan ajustes
   de cobro automáticamente.
