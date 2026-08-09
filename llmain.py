import os
import numpy as np
import uuid


# LangChain
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from sentence_transformers import SentenceTransformer

# Vector DB
import chromadb



# LLM (Groq)
from groq import Groq



# =========================
# LOAD EMBEDDING MODEL
# =========================

embed_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# =========================
# LOAD CHROMADB
# =========================

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    name="pdf_docs"
)

# =========================
# GROQ
# =========================

client_groq = Groq(
    api_key="YOUR_GROQ_API_KEY"
)

# =========================
# RETRIEVE
# =========================

def retrieve(query, top_k=5):

    query_embedding = embed_model.encode(
        [query]
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    return list(set(results["documents"][0]))

# =========================
# RAG
# =========================
def rag(query):

    docs = retrieve(query)

    context = "\n\n".join(docs)

    prompt = f"""
You are a strict assistant.

Answer ONLY using the provided context.

Context:
{context}

Question:
{query}

Answer:
"""

    response = client_groq.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=120
    )

    answer = response.choices[0].message.content.strip()

    # =========================
    # CUSTOM FALLBACK MESSAGE
    # =========================

    if (
        "information not found" in answer.lower()
        or "not mentioned" in answer.lower()
        or "there is no information" in answer.lower()
        or "not available" in answer.lower()
        or "not mentioned in the provided context" in answer.lower()
    ):

        answer = """
Sorry, the requested information is not available in the provided documents.

Please contact the university for more details.

📞 Phone: 04366-277230  
📧 Email: admissions@cutn.ac.in
"""

    return answer

'''def rag(query):

    docs = retrieve(query)
    context = "\n\n".join(docs)

    prompt = f"""
Answer only from context.
Keep it short.

Context:
{context}

Question:
{query}

Answer:
"""

    response = client_groq.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=100
    )

    return response.choices[0].message.content.strip()'''

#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
'''You are a strict assistant.

Answer ONLY using the provided context.
DO NOT use outside knowledge.
DO NOT guess.

Give a short and clear answer from the context.
Do not repeat sentences.

If the answer is not clearly present, say:
"Information not found in the document."'''