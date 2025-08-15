import requests

API_BASE = "http://localhost:8000"

# employees_1000.xlsx" - 1000 rows
# managers_feedback.docx


def test_excel_rag():
    """
    Test the RAG system on an Excel file
    """

    # Ingest the uploaded file
    ingest_response = requests.post(f"{API_BASE}/ingest_test")
    if ingest_response.status_code != 200:
        print("Ingestion failed:", ingest_response.text)
        return
    print("Ingestion successful:", ingest_response.json())

    # Query the RAG for an employee's manager
    query_data = {
        # "question": "Who is the manager of Jason Lane?",
        "question": "What is the Joann ward's feedback?",
        "chat_history": []
    }
    query_response = requests.post(f"{API_BASE}/query_test", json=query_data)
    if query_response.status_code == 200:
        data = query_response.json()
        print("Answer:", data["answer"])
        print("Sources:", data["sources"])
    else:
        print("Query failed:", query_response.text)


if __name__ == "__main__":
    test_excel_rag()
