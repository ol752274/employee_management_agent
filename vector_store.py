from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

DB_PATH = "vector_db"

def create_vector_store(chunks):
    print("🔄 Creating embeddings using HuggingFace model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)

    print(f"✅ Vector DB saved at '{DB_PATH}'")


def load_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    return db
