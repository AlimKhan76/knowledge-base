import os

from src.indexer import get_vector_score
import config


def get_retriever():
    """Return a retriever from Pinecone vectorstore"""
    vectorstore = get_vector_score()
    return vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": config.TOP_K}
    )


def format_docs(docs):
    """Join retrieved chunks into one string for the prompt"""
    return "\n\n".join(d.page_content for d in docs)


def get_source_labels(docs):
    """Extract readable source labels from retrieved chunks"""
    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        if source.startswith("http"):
            sources.append(source)
        else:
            sources.append(os.path.basename(source))

    # Remove duplicate
    seen = set()
    return [s for s in sources if not (s in seen or seen.add(s))]
