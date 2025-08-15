import streamlit as st
import requests
import os

API_BASE = "http://localhost:8000"

st.title("Multi-RAG Interface")

# Upload documents
uploaded_file = st.file_uploader("Upload a document (TXT, DOCX, XLSX)", type=["txt", "docx", "xlsx", "xls"])
if uploaded_file:
    files = {'file': (uploaded_file.name, uploaded_file.getvalue())}
    response = requests.post(f"{API_BASE}/upload", files=files)
    if response.status_code == 200:
        st.success("Document uploaded !")
    else:
        st.error("Error on upload")

# Liste and delete documents
st.subheader("Documents uploaded")
response = requests.get(f"{API_BASE}/list_files")
if response.status_code == 200:
    files = response.json()["files"]
    for file in files:
        col1, col2 = st.columns([4, 1])
        col1.write(file)
        if col2.button("Delete", key=file):
            del_response = requests.delete(f"{API_BASE}/delete_file/{file}")
            if del_response.status_code == 200:
                st.success(f"{file} deleted")
                st.rerun()
else:
    st.error("Erreeor on file list")

# Ingest documents
if st.button("Ingest the documents"):
    response = requests.post(f"{API_BASE}/ingest")
    if response.status_code == 200:
        st.success("Documents ingested !")
    else:
        st.error("Error on ingestion")

# Query
st.subheader("Ask a question")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Your question...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Send history excluding the last (current) message
    history = st.session_state.messages[:-1]
    response = requests.post(f"{API_BASE}/query", json={"question": prompt, "chat_history": history})
    if response.status_code == 200:
        data = response.json()
        answer = data["answer"]
        sources = data["sources"]
        full_answer = answer
        if sources:
            full_answer += f"\n\nSources: {', '.join(sources)}"
        st.session_state.messages.append({"role": "assistant", "content": full_answer})
        with st.chat_message("assistant"):
            st.markdown(full_answer)
    else:
        st.error("Error on the request")