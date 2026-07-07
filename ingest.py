import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PAPERS_DIR = "papers"
CHROMA_DIR = "chroma_db"


def load_all_pdfs(papers_dir):
    documents = []

    pdf_files = [f for f in os.listdir(papers_dir) if f.lower().endswith(".pdf")]

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {papers_dir}")

    print(f"Found {len(pdf_files)} PDF(s):")
    for filename in pdf_files:
        filepath = os.path.join(papers_dir, filename)
        print(f"  - {filename}")

        loader = PyPDFLoader(filepath)
        docs = loader.load()
        documents.extend(docs)

    return documents


def main():
    print("Step 1: Loading PDFs...")
    documents = load_all_pdfs(PAPERS_DIR)
    print(f"Loaded {len(documents)} pages total.\n")

    print("Step 2: Chunking...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.\n")

    print("--- Sample chunk 0 ---")
    print(chunks[0].page_content[:300])

    print("Step 3: Embedding + storing in ChromaDB...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )

    print(f"Done. Vector store saved to '{CHROMA_DIR}/'.")
    print(f"Total chunks indexed: {vectorstore._collection.count()}")


if __name__ == "__main__":
    main()