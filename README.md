# Hapoalim Multi-RAG Project

## Installation
poetry install

## Run API (backend)
python main.py  # http://localhost:8000

## Run Streamlit (frontend)
streamlit run streamlit_app.py  # http://localhost:8501

## Endpoints API
- POST /upload: Upload file
- POST /ingest: Ingest documents
- POST /query: Ask a question
- GET /list_files: List uploaded files
- DELETE /delete_file/{filename}: Delete file

## .env
- embeddings  
EMBEDDING_MODEL=
- LLM config  
LLM_PROVIDER=openai  
LLM_MODEL=gpt-4o  
OPENAI_API_KEY=
- Chroma persistence  
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_PERSIST_DIR_TEST=./chroma_db_test
- collection  
CHROMA_COLLECTION=hapoalim
- TOKENIZERS_PARALLELISM=false
- Anonymized telemetry enabled
ANONYMIZED_TELEMETRY=False

## About testing
There are 2 ways to test:
- through Streamlit (friendly UI)
- through the main function in test_rag  
Each one creates its own uploads folder for all the docs to ingest, has its own chroma_db DB, and even some API endpoints
  (I would do another api_test.py and use TestClient as improvement)  
- In uploads_test I already put 2 files (one excel and one word) to use for the test_rag.py  
- For the streamlit, I put the 2 same docs in the docs directory and from there you will upload them to test


## Test API
python tests/test_rag.py

## Exemple question
 - "Who is the manager of Jason Lane?" (answer: Joann Ward)
 - "What is the Joann ward's feedback?" (answer: Joann Ward's feedback is that the company should adopt more 
sustainable business practices.)


## About the architecture
Tech stack: FastAPI, Uvicorn, Langchain, ChromaDB (as vector db),
HuggingFaceEmbeddings (model in .env or another one by default. Becareful to use the same dimension or to reset the chroma_db if you 
think to change model dimension)

Handling 3 types of files (.txt, .docx, .xlsx/.xls) 


