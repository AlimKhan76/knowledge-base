from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
import requests
from bs4 import BeautifulSoup
import config
from langchain_core.documents import Document


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL, google_api_key=config.GOOGLE_API_KEY
    )


def get_vector_score():
    """Connect to the existing Pinecone index"""
    return PineconeVectorStore(
        index_name=config.PINECONE_INDEX,
        embedding=get_embeddings(),
        pinecone_api_key=config.PINECONE_API_KEY,
    )


def chunk_documents(documents):
    """Split documents into chunk"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)


def index_documents(documents, source_label):
    """Chunk and push a list of documents to PineCone"""
    chunks = chunk_documents(documents)
    print(f"{len(chunks)} chunks created")

    vectorstore = get_vector_score()
    vectorstore.add_documents(chunks)
    print(f"Pushed to pinecone - source: {source_label}")


def load_docs_folder():
    """Load all .txt .md from docs/ folder"""
    documents = []

    # .txt files
    txt_loader = DirectoryLoader(
        config.DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader, silent_errors=True
    )
    documents.extend(txt_loader.load())

    # .pdf files
    pdf_loader = DirectoryLoader(
        config.DOCS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader, silent_errors=True
    )
    documents.extend(pdf_loader.load())

    # .md files
    md_loader = DirectoryLoader(
        config.DOCS_DIR,
        glob="**/*.md",
        loader_cls=UnstructuredMarkdownLoader,
        silent_errors=True,
    )
    documents.extend(md_loader.load())

    return documents


def scrape_url(url):
    """Scrape a web page and return it as a Document."""
    print(f"Scraping {url}")
    headers = {"User-Agent": "Mozilla/5.0"}

    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # remove noise
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    # clean up excessive blank lines
    lines = [line for line in text.splitlines() if line.strip()]
    clean_text = "\n".join(lines)

    return Document(page_content=clean_text, metadata={"source": url})
