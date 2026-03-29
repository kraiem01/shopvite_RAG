import os
import json
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_PATH = "./data"
DB_PATH = "./vectorstores/db/"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_json_faq(filepath: str) -> List[Document]:
    """
    Loads the e-commerce FAQ JSON file and converts each Q/A pair into a Document.
    The JSON has structure: {"questions": [{"question": "...", "answer": "..."}, ...]}
    """
    documents = []
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data.get("questions", [])
    source_name = os.path.basename(filepath)

    for item in items:
        question = item.get("question", "").strip()
        answer = item.get("answer", "").strip()
        if question and answer:
            text = f"Question: {question}\nAnswer: {answer}"
            documents.append(Document(
                page_content=text,
                metadata={"source": source_name}
            ))

    print(f"  Loaded {len(documents)} Q/A pairs from {source_name}")
    return documents


def load_txt_file(filepath: str) -> List[Document]:
    """Loads a plain text file as a single Document."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    source_name = os.path.basename(filepath)
    print(f"  Loaded text file: {source_name}")
    return [Document(page_content=content, metadata={"source": source_name})]


def create_vector_db() -> None:
    """
    Creates a vector database from all documents in the data directory.
    Supports .json (FAQ format) and .txt files.

    Raises:
        FileNotFoundError: If the data directory does not exist.
        ValueError: If no documents are found or embedding fails.
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data directory '{DATA_PATH}' not found.")

    documents: List[Document] = []

    print(f"Loading documents from '{DATA_PATH}'...")
    for filename in os.listdir(DATA_PATH):
        filepath = os.path.join(DATA_PATH, filename)

        if filename.endswith(".json"):
            documents.extend(load_json_faq(filepath))
        elif filename.endswith(".txt"):
            documents.extend(load_txt_file(filepath))
        else:
            print(f"  Skipping unsupported file: {filename}")

    if not documents:
        raise ValueError("No documents loaded. Check your data/ directory.")

    print(f"\nTotal documents loaded: {len(documents)}")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks created from documents.")

    print(f"Total chunks after splitting: {len(chunks)}")

    # Create embeddings using a lightweight local model
    print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"}
    )

    # Build and persist the Chroma vector store
    print(f"Building vector store at '{DB_PATH}'...")
    os.makedirs(DB_PATH, exist_ok=True)
    db = Chroma.from_documents(
        chunks,
        embedding_model,
        persist_directory=DB_PATH
    )
    print(f" Vector DB created successfully with {len(chunks)} chunks.")


if __name__ == "__main__":
    try:
        create_vector_db()
    except Exception as e:
        print(f" Error during ingestion: {e}")
        exit(1)