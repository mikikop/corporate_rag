from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from rag_multiformat.llm.llm_module import get_llm
from rag_multiformat.vectordb.chroma import get_chroma_client
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prevent tokenizer parallelism warning from HuggingFace
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Disable Chroma anonymized telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"


def get_rag_chain(chroma_path):
    llm = get_llm()
    vector_store = get_chroma_client(chroma_path)
    retriever = vector_store.as_retriever(search_type="similarity",
                                          search_kwargs={"k": 200})

    # Prompt for rephrasing questions based on history (history-aware retriever)
    rephrase_question_system_template = (
        "Given a chat history and the latest user question, "
        "formulate a standalone question in the language of the user question. "
        "If the question references previous context (e.g., 'his manager' from a prior answer), "
        "include that context explicitly (e.g., 'the manager of Mandy Ortega from employees_1000.xlsx'). "
        "Link information from multiple files if needed (e.g., name from Excel, feedback from Docx). "
        "Do NOT answer the question, just reformulate it if needed and otherwise return it as is."
    )
    rephrase_question_prompt = ChatPromptTemplate.from_messages([
        ("system", rephrase_question_system_template),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm=llm,
        retriever=retriever,
        prompt=rephrase_question_prompt
    )

    # Prompt for answering with retrieved context
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Handle questions in any language. "
        "Use ONLY the following pieces of retrieved context to answer the question. "
        "Don't use your own knowledge. If you don't know the answer, say that you don't know. "
        "Keep the answer concise. "
        "Do not include any 'Sources:' line in your answer. "
        "The list of sources will be provided to the user separately.\n\n"
        "{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    qa_chain = create_stuff_documents_chain(llm=llm, prompt=qa_prompt)

    # Combine into full retrieval chain with history
    combined_chain = create_retrieval_chain(
        history_aware_retriever,
        qa_chain
    )

    return combined_chain


def query_rag(question, chroma_path: str, chat_history=None):
    chain = get_rag_chain(chroma_path)
    # Format history as list of HumanMessage/AIMessage for LangChain
    formatted_history = []
    if chat_history:
        for msg in chat_history:
            if msg["role"] == "user":
                formatted_history.append({"role": "human", "content": msg["content"]})
            elif msg["role"] == "assistant":
                formatted_history.append({"role": "ai", "content": msg["content"]})

    result = chain.invoke({"input": question, "chat_history": formatted_history})
    # logger.info("Reformulated question:", result["input"])
    return result["answer"], result["context"]
