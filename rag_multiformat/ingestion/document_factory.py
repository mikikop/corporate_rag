from langchain_community.document_loaders import TextLoader, Docx2txtLoader
from langchain_core.documents import Document
from pathlib import Path
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_documents(upload_dir: str = "uploads"):
    """
    Loads documents from various file types in the upload directory.
    For Excel, loads each row as a separate Document with key-value formatted content.
    """
    documents = []
    upload_path = Path(upload_dir)
    for file_path in upload_path.glob("*"):
        try:
            if file_path.suffix == ".txt":
                # Load TXT files
                loader = TextLoader(str(file_path))
                docs = loader.load()
            elif file_path.suffix == ".docx":
                # Load DOCX files
                loader = Docx2txtLoader(str(file_path))
                docs = loader.load()
            elif file_path.suffix in [".xlsx", ".xls"]:
                # Load Excel with Pandas
                # Reads the first sheet; for multi-sheets, use pd.ExcelFile and loop over sheets
                df = pd.read_excel(str(file_path))
                # Create one Document per row for fine-grained ingestion
                for index, row in df.iterrows():
                    # Format row content as key-value pairs (makes it easy for LLM to extract info like manager)
                    row_content = f"Row {index + 1}:\n" + "\n".join([
                        f"{col.strip()}: {str(val).strip() if pd.notna(val) else 'N/A'}"
                        for col, val in row.items()
                    ])
                    # Enriched metadata for better retrieval
                    metadata = {
                        "source": file_path.name,
                        "file_type": "excel",
                        "row_number": index + 1,
                        "full_name": f"{str(row.get('First Name', 'N/A')).strip()} {str(row.get('Last Name', 'N/A')).strip()}".strip(),
                        "manager_name": str(row.get('Manager', 'unknown')).strip()
                    }
                    doc = Document(page_content=row_content, metadata=metadata)
                    # logger.info(
                    #     f"Metadata for row {index + 1} in {file_path.name}: {metadata}")  # Debug: Print metadata for verification
                    documents.append(doc)
                # Skip general doc handling for Excel
                continue
            else:
                # Skip unsupported files
                continue

            # Handle loaded docs from TXT or DOCX (convert to Document if needed)
            for doc in docs:
                if isinstance(doc, tuple) and len(doc) == 2:
                    # Handle potential tuple output from loaders
                    page_content, metadata = doc
                    if not isinstance(metadata, dict):
                        metadata = {}
                    doc = Document(page_content=page_content, metadata=metadata)
                elif not isinstance(doc, Document):
                    # Fallback: Convert non-Document to Document
                    doc = Document(page_content=str(doc), metadata={})

                # Add source metadata
                doc.metadata["source"] = file_path.name
                logger.info(f"Metadata for {file_path.name}: {doc.metadata}")  # Debug
                documents.append(doc)

        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            continue

    return documents
