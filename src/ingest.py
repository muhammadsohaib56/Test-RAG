import os
import pickle
import faiss
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Load environment
load_dotenv()

# Resolve paths relative to project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, os.getenv("PDF_PATH"))
VECTOR_STORE_PATH = os.path.join(PROJECT_ROOT, os.getenv("VECTOR_STORE_PATH"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

def ingest():
    # Load PDF
    loader = PyPDFLoader(DATA_PATH)
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    # Load free embedding model
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Convert to vectors
    texts = [doc.page_content for doc in docs]
    vectors = model.encode(texts, show_progress_bar=True)

    # Create FAISS index
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    # Save FAISS index and texts
    faiss.write_index(index, VECTOR_STORE_PATH + ".faiss")
    with open(VECTOR_STORE_PATH + ".pkl", "wb") as f:
        pickle.dump(texts, f)

    print("✅ Ingestion complete. FAISS index saved.")

if __name__ == "__main__":
    ingest()
