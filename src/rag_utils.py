from pathlib import Path
import hashlib

from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_PATH = PROJECT_ROOT / "data" / "docs"
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "engineering_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _chunk_id(doc):
    """Stable ID per chunk, so re-indexing overwrites instead of duplicating."""
    key = f"{doc.metadata.get('source', '')}::{doc.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_vectorstore(rebuild=False):
    """
    Load the persisted Chroma index, building it from data/docs/*.txt
    the first time (or when rebuild=True).
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )

    if rebuild or vectorstore._collection.count() == 0:
        if not DOCS_PATH.exists():
            raise FileNotFoundError(f"Docs folder not found at: {DOCS_PATH}")

        documents = []
        for path in sorted(DOCS_PATH.glob("*.txt")):
            documents.extend(TextLoader(str(path), encoding="utf-8").load())

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        split_docs = splitter.split_documents(documents)

        vectorstore.add_documents(split_docs, ids=[_chunk_id(d) for d in split_docs])

    return vectorstore