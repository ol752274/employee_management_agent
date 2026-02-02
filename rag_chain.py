from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from vector_store import load_vector_store
from dotenv import load_dotenv

load_dotenv()

def get_rag_chain():
    db = load_vector_store()
    retriever = db.as_retriever(search_kwargs={"k": 4})

    # Prompt Template
    prompt = ChatPromptTemplate.from_template("""
You are an AI Employee Support Assistant.

Answer the question using ONLY the context provided below.
If the answer is not found in the context, say:
"I could not find this information in the company documents."

Be professional, clear, and concise. Mention the policy name if available.

Context:
{context}

Question:
{question}

Answer:
""")

    # Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0
    )

    # Convert retrieved docs into text
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # RAG Chain using LCEL
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
