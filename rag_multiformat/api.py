import os
# Prevent tokenizer parallelism warning from HuggingFace
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Disable Chroma anonymized telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from rag_multiformat.ingestion.document_factory import load_documents
from rag_multiformat.ingestion.chunker import chunk_documents
from rag_multiformat.ingestion.embedding_store import store_embeddings
from rag_multiformat.query_engine.engine import query_rag
from pathlib import Path
import shutil


app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.chmod(UPLOAD_DIR, 0o755)
UPLOAD_DIR_TEST = "uploads_test"


class Query(BaseModel):
    question: str
    chat_history: list = []  # Add this: list of dicts like [{"role": "user", "content": "..."}, ...]


## STREAMLIT ##
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = Path(UPLOAD_DIR) / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "message": "Upload succeeded"}


@app.post("/ingest")
async def ingest_documents():
    documents = load_documents(UPLOAD_DIR)
    if not documents:
        raise HTTPException(status_code=400, detail="No document to ingest")
    chunks = chunk_documents(documents)
    store_embeddings(chunks, os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
    return {"message": f"{len(chunks)} chunks ingested"}


@app.get("/list_files")
async def list_files():
    files = os.listdir(UPLOAD_DIR)
    return {"files": files}


@app.post("/query")
async def query(query: Query):
    chroma_path = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    answer, retrieved_docs = query_rag(query.question, chroma_path, query.chat_history)

    # Sources uniques par nom de fichier
    unique_sources = sorted({doc.metadata.get("source", "unknown") for doc in retrieved_docs})

    return {
        "answer": answer,
        "sources": unique_sources,  # Liste unique
    }


@app.delete("/delete_file/{filename}")
async def delete_file(filename: str):
    file_path = Path(UPLOAD_DIR) / filename
    if file_path.exists():
        file_path.unlink()
        return {"message": "Deleted"}
    raise HTTPException(status_code=404, detail="File not found")


## TEST ##

# @app.post("/upload_test")
# async def upload_file(file: UploadFile = File(...)):
#     file_path = Path(UPLOAD_DIR_TEST) / file.filename
#     with open(file_path, "wb") as buffer:
#         shutil.copyfileobj(file.file, buffer)
#     return {"filename": file.filename, "message": "Upload test succeeded"}


@app.post("/ingest_test")
async def ingest_test_documents():
    documents = load_documents(UPLOAD_DIR_TEST)
    if not documents:
        raise HTTPException(status_code=400, detail="No test document ingested")
    chunks = chunk_documents(documents)
    store_embeddings(chunks, os.getenv("CHROMA_PERSIST_DIR_TEST", "./chroma_db_test"))
    return {"message": f"{len(chunks)} test chunks ingested"}


@app.post("/query_test")
async def query(query: Query):
    chroma_path = os.getenv("CHROMA_PERSIST_DIR_TEST", "./chroma_db_test")
    os.chmod(chroma_path, 0o755)
    answer, retrieved_docs = query_rag(query.question, chroma_path, query.chat_history)

    # Sources uniques par nom de fichier
    unique_sources = sorted({doc.metadata.get("source", "unknown") for doc in retrieved_docs})

    return {
        "answer": answer,
        "sources": unique_sources,  # Liste unique
    }
