from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    # Filter valid Document objects
    valid_documents = [doc for doc in documents if isinstance(doc, Document)]
    if len(valid_documents) < len(documents):
        logger.warning(f"{len(documents) - len(valid_documents)} non-Document objects filtered out")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(valid_documents)
    return chunks
