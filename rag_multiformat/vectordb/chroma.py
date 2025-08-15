import os
# Prevent tokenizer parallelism warning from HuggingFace
os.environ["TOKENIZERS_PARALLELISM"] = "False"
# Disable Chroma anonymized telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv


load_dotenv()

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-mpnet-base-v2")


def get_chroma_client(chroma_path: str):
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    return Chroma(persist_directory=chroma_path, embedding_function=embeddings)