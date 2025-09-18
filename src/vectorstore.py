import os
import pickle
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Load env
load_dotenv()
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

def load_vectorstore():
    index = faiss.read_index(VECTOR_STORE_PATH + ".faiss")
    with open(VECTOR_STORE_PATH + ".pkl", "rb") as f:
        texts = pickle.load(f)
    return index, texts

def search(query, k=3):
    index, texts = load_vectorstore()
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_vector = model.encode([query])
    distances, indices = index.search(query_vector, k)
    results = [texts[i] for i in indices[0]]
    return results
