from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains.question_answering import load_qa_chain

from pypdf import PdfReader
from docx import Document

import pandas as pd
import os

from dotenv import load_dotenv

load_dotenv()


# ---------------- READ PDF ---------------- #

def read_pdf(file):

    text = ""

    pdf_reader = PdfReader(file)

    for page in pdf_reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text

    return text


# ---------------- READ DOCX ---------------- #

def read_docx(file):

    doc = Document(file)

    text = "\n".join([para.text for para in doc.paragraphs])

    return text


# ---------------- READ TXT ---------------- #

def read_txt(file):

    return file.read().decode("utf-8")


# ---------------- READ EXCEL ---------------- #

def read_excel(file):

    df = pd.read_excel(file)

    return df.to_string()


# ---------------- PROCESS FILE ---------------- #

def extract_text(uploaded_files):

    all_text = ""

    for file in uploaded_files:

        file_name = file.name.lower()

        if file_name.endswith(".pdf"):
            all_text += read_pdf(file)

        elif file_name.endswith(".docx"):
            all_text += read_docx(file)

        elif file_name.endswith(".txt"):
            all_text += read_txt(file)

        elif file_name.endswith(".xlsx"):
            all_text += read_excel(file)
    
        elif file_name.endswith(".csv"):
            all_text += read_csv(file)

    return all_text


# ---------------- TEXT CHUNKS ---------------- #

def get_text_chunks(text):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)

    return chunks


# ---------------- VECTOR STORE ---------------- #

def create_vector_store(text_chunks):

    embeddings = OpenAIEmbeddings()

    vector_store = FAISS.from_texts(
        text_chunks,
        embedding=embeddings
    )

    vector_store.save_local("faiss_index")


# ---------------- ASK QUESTION ---------------- #

def ask_question(user_question):

    embeddings = OpenAIEmbeddings()

    new_db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = new_db.similarity_search(user_question)

    llm = ChatOpenAI(
        temperature=0,
        model="gpt-3.5-turbo"
    )

    chain = load_qa_chain(
        llm,
        chain_type="stuff"
    )

    response = chain.run(
        input_documents=docs,
        question=user_question
    )

    return response

# ---------------- READ CSV ---------------- #

def read_csv(file):

    df = pd.read_csv(file)

    return df.to_string()