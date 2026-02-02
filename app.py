import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_chain import get_rag_chain
from vector_store import load_vector_store

load_dotenv()
FRONTEND_URL = os.getenv("FRONTEND_URL")

app = FastAPI(title="AI Employee Support Assistant")

# 🔥 CORS MUST BE RIGHT AFTER app creation
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

qa_chain = get_rag_chain()
db = load_vector_store()

class QuestionRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(request: QuestionRequest):
    retriever = db.as_retriever(search_kwargs={"k": 4})

# New LangChain way to retrieve documents
    docs = retriever.invoke(request.question)

    answer = qa_chain.invoke(request.question)

    sources = list(set(doc.metadata.get("source", "Unknown") for doc in docs))
    list(set(doc.metadata.get("source", "Unknown") for doc in docs))

    return {
        "question": request.question,
        "answer": answer,
        "sources": sources
    }
