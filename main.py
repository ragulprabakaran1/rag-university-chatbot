import os
import numpy as np
import uuid
from typing import List, Dict, Any

# LangChain
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from sentence_transformers import SentenceTransformer

# Vector DB
import chromadb

# LLM
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# =========================
# STEP 1: LOAD PDF
# =========================
dir_loader = DirectoryLoader(
    "data/pdf",
    glob="**/*.pdf",
    loader_cls=PyMuPDFLoader
)

pdf_documents = dir_loader.load()
print(f"📄 Loaded {len(pdf_documents)} documents")

# =========================
# STEP 2: SPLIT
# =========================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(pdf_documents)
print(f"✅ Split into {len(chunks)} chunks")

texts = [doc.page_content for doc in chunks]

# =========================
# STEP 3: EMBEDDINGS
# =========================
print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = embed_model.encode(texts)

# =========================
# STEP 4: CHROMADB
# =========================
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(name="pdf_docs")

ids = [str(uuid.uuid4()) for _ in texts]

collection.add(
    ids=ids,
    documents=texts,
    embeddings=embeddings.tolist()
)

print("✅ Stored in ChromaDB")

# =========================
# STEP 5: RETRIEVER
# =========================
def retrieve(query, top_k=3):
    query_embedding = embed_model.encode([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    return list(set(results['documents'][0]))

# =========================
# STEP 6: SLM (Small Language Model)
# =========================
print("Loading SLM...")

#model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
model_name = "microsoft/phi-2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32   # 🔥 IMPORTANT for CPU
)

print("✅ SLM loaded")  

# =========================
# STEP 7: RAG FUNCTION
# =========================
def rag(query):
    docs = retrieve(query)
    if not docs:
        return "Information not found in the document."

    context = "\n\n".join(docs)
    if len(context.strip()) == 0:
        return "Information not found in the document."
    print("\n📄 SOURCE TEXT:\n", context)
    
    prompt = f"""
You are a strict assistant.

Answer ONLY using the provided context.
DO NOT use outside knowledge.
DO NOT guess.

If the answer is not clearly present, say:
"Information not found in the document."

Context:
{context}

Question:
{query}

Answer:
"""

    '''prompt = f"""
You are a helpful AI assistant.

Answer the question using ONLY the context below.
Write the answer in 1-2 clear sentences.
Do not repeat words unnecessarily.

Context:
{context}

Question:
{query}

Answer:
"""'''

    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
    **inputs,
    max_new_tokens=60,
    temperature=0.2,
    do_sample=True,
    repetition_penalty=1.7
)

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only final answer
    if "Answer:" in response:
        response = response.split("Answer:")[-1]

    return response.strip()

# =========================
# TEST
# =========================
query = "What is Lists?"

answer = rag(query)

print("\n🤖 Answer:\n", answer)