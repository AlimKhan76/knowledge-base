# src/cli.py
import os
from langchain_core.messages import HumanMessage, AIMessage
from src.indexer import load_docs_folder, scrape_url, index_documents
from src.retriever import get_retriever, get_source_labels
from src.chain import build_chain


def run():
    print("\n" + "═" * 52)
    print("   📚 Knowledge Base — RAG Chat")
    print("═" * 52)
    print("Commands:")
    print("  /add url <url>   — scrape and index a webpage")
    print("  /add docs        — index everything in docs/ folder")
    print("  /sources         — show sources from last answer")
    print("  /clear           — reset conversation memory")
    print("  /quit            — exit")
    print("═" * 52 + "\n")

    # Set up retriever and chain
    retriever = get_retriever()
    chain, last_docs = build_chain(retriever)
    chat_history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── /quit ──────────────────────────────────────
        if user_input.lower() == "/quit":
            print("Goodbye!")
            break

        # ── /clear ─────────────────────────────────────
        if user_input.lower() == "/clear":
            chat_history.clear()
            print("🧹 Memory cleared.\n")
            continue

        # ── /sources ───────────────────────────────────
        if user_input.lower() == "/sources":
            if last_docs:
                print("\n📎 Sources used in last answer:")
                for doc in last_docs:
                    source = doc.metadata.get("source", "unknown")
                    label = (
                        source
                        if source.startswith("http")
                        else os.path.basename(source)
                    )
                    print(f"   • {label}")
                    print(f'     "{doc.page_content[:100].strip()}..."')
                print()
            else:
                print("No sources yet — ask a question first.\n")
            continue

        # ── /add docs ──────────────────────────────────
        if user_input.lower() == "/add docs":
            print("📂 Loading docs/ folder...")
            documents = load_docs_folder()
            if not documents:
                print("❌ No documents found in ./docs\n")
            else:
                print(f"   Found {len(documents)} file(s)")
                index_documents(documents, "docs/ folder")
                print()
            continue

        # ── /add url <url> ─────────────────────────────
        if user_input.lower().startswith("/add url "):
            url = user_input[9:].strip()
            if not url.startswith("http"):
                print(
                    "❌ Please provide a full URL starting with http:// or https://\n"
                )
                continue
            try:
                doc = scrape_url(url)
                index_documents([doc], url)
                print()
            except Exception as e:
                print(f"❌ Failed to scrape {url}: {e}\n")
            continue

        # ── Regular question ───────────────────────────
        answer = chain.invoke({"question": user_input, "chat_history": chat_history})

        # Update memory
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=answer))

        print(f"\nBot: {answer}")

        # Auto-show sources after every answer
        if last_docs:
            sources = get_source_labels(last_docs)
            print(f"📎 Sources: {', '.join(sources)}")

        print()
