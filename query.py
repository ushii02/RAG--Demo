from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

CHROME_DIR = "chroma_db"
TOP_K = 6
OLLAMA_MODEL = "llama3.2"


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma(
        persist_directory=CHROME_DIR,
        embedding_function=embeddings,
    )

    return vectorstore


def retrieve_chunks(vectorstore, query, k=TOP_K):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    return retriever.invoke(query)


def build_prompt(query, chunks):
    context = "\n\n".join(
        f"[Source: {c.metadata.get('source')}]\n{c.page_content}"
        for c in chunks
    )

    prompt = f"""Answer the question using ONLY the context below.
    If the answer isn't in the context, say so clearly.

    Context:
    {context}

Question: {query}
"""

    return prompt


def generate_answer(llm, prompt):
    response = llm.invoke(prompt)

    return response.content


def main():
    print("Loading vector store...")
    vectorstore = load_vectorstore()

    llm = ChatOllama(model=OLLAMA_MODEL)

    print("\nRAG Query Tool (local, free) - type 'exit' to quit \n")
    while True:
        query = input("Ask a question: ").strip()

        if query.lower() in ("exit", "quit"):
            break

        if not query:
            continue

        chunks = retrieve_chunks(vectorstore, query)

        print("\n--- Retrieved Chunks --- ")
        for c in chunks:
            print(f"[Source: {c.metadata.get('source')}]")
            print(c.page_content[:300])
            print("... \n")

        print("Generating answer, please wait...")

        prompt = build_prompt(query, chunks)
        answer = generate_answer(llm, prompt)

        print("\n--- Answer ---")
        print(answer)
        print()


if __name__ == "__main__":
    main()