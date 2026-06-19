from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from src.retriever import format_docs
import config


def get_llm():
    return GoogleGenerativeAI(
        model=config.LLM_MODEL,
        temperature=config.TEMPERATURE,
        google_api_key=config.GOOGLE_API_KEY,
    )


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful assistant that answers questions \
based strictly on the provided context documents.

Rules:
- Answer ONLY from the context below
- If the answer isn't in the context, say exactly: "I don't have that information in my documents."
- Be concise and direct
- Do not make up information

Context:
{context}""",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


def build_chain(retriever):
    """
    Build the RAG chain with memory support.
    Returns the chain and a shared list that holds the last
    retrieved docs so cli.py can display sources.
    """
    llm = get_llm()
    last_docs = []

    def retrieve_and_store(input_dict):
        question = input_dict["question"]
        docs = retriever.invoke(question)
        last_docs.clear()
        last_docs.extend(docs)
        return format_docs(docs)

    chain = (
        {
            "context": RunnableLambda(retrieve_and_store),
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return chain, last_docs
