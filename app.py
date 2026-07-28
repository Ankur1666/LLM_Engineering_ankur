import streamlit as st

from rag_utils import (
    extract_text,
    get_text_chunks,
    create_vector_store,
    ask_question
)

st.set_page_config(page_title="AI Team Operations Assistant")

st.title("🤖 AI Team Operations Assistant")

st.write(
    "Upload employee updates, leave trackers, PDFs, Excel sheets, and ask AI questions."
)

# ---------------- FILE UPLOAD ---------------- #

uploaded_files = st.file_uploader(
    "Upload Files",
    accept_multiple_files=True,
    type=["pdf", "docx", "txt", "xlsx", "csv"]
)

# ---------------- PROCESS FILES ---------------- #

if st.button("Process Files"):

    with st.spinner("Processing documents..."):

        raw_text = extract_text(uploaded_files)

        text_chunks = get_text_chunks(raw_text)

        create_vector_store(text_chunks)

    st.success("Files processed successfully!")

# ---------------- USER QUESTION ---------------- #

user_question = st.text_input("Ask a Question")

if user_question:

    with st.spinner("Thinking..."):

        response = ask_question(user_question)

    st.write("## AI Response")

    st.write(response)