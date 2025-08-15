from rag_multiformat.vectordb.chroma import get_chroma_client
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.documents import Document
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


def store_embeddings(chunks, chroma_path):
    # Ensure all chunks are Document objects
    valid_chunks = [chunk for chunk in chunks if isinstance(chunk, Document)]
    if len(valid_chunks) < len(chunks):
        logger.info(f"{len(chunks) - len(valid_chunks)} non-Document objects filtered out")

    # Print for debugging
    for chunk in valid_chunks:
        logger.info(f"Chunk type: {type(chunk)}, Has metadata: {hasattr(chunk, 'metadata')}")

    # Filter complex metadata - call on the list since the function expects List[Document]
    filtered_chunks = filter_complex_metadata(valid_chunks)

    vector_store = get_chroma_client(chroma_path)
    vector_store.add_documents(filtered_chunks)
    return vector_store
