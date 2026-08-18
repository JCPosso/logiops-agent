# ui/streamlit_app.py
import time

import requests
import streamlit as st

API_URL = "http://localhost:8000/chat"

st.set_page_config(page_title="LogiOps Agent", page_icon="📦")
st.title("LogiOps Agent")
st.caption("Asistente de operaciones logísticas — RAG + SQL + escalamiento")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("elapsed") is not None:
            st.caption(f"⏱️ Respondido en {message['elapsed']:.1f}s")

question = st.chat_input("Escribe tu pregunta sobre pedidos, envíos o inventario...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        start_time = time.monotonic()
        with st.spinner("Pensando..."):
            response = requests.post(
                API_URL,
                json={"conversation_id": st.session_state.conversation_id, "question": question},
                timeout=60,
            )
        elapsed = time.monotonic() - start_time

        if response.status_code != 200:
            st.error(f"Error del servidor ({response.status_code}): {response.text}")
        else:
            data = response.json()
            st.session_state.conversation_id = data["conversation_id"]

            answer = data["answer"]
            if data.get("sources"):
                answer += "\n\n**Fuentes:** " + ", ".join(data["sources"])

            st.write(answer)
            st.caption(f"⏱️ Respondido en {elapsed:.1f}s")

    if response.status_code == 200:
        st.session_state.messages.append({"role": "assistant", "content": answer, "elapsed": elapsed})
