from pathlib import Path
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def load_vectorstore():
    project_root = Path(__file__).resolve().parent.parent
    docs_path = project_root / "data" / "docs"
    chroma_path = project_root / "chroma_db"

    if not docs_path.exists():
        raise FileNotFoundError(f"Docs folder not found at: {docs_path}")

    documents = []

    for filename in os.listdir(docs_path):
        if filename.endswith(".txt"):
            loader = TextLoader(str(docs_path / filename), encoding="utf-8")
            documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    split_docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=str(chroma_path)
    )

    return vectorstore