import uuid
import chromadb

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyMuPDFLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from sentence_transformers import SentenceTransformer

# =========================
# LOAD PDF
# =========================

dir_loader = DirectoryLoader(
    "data/pdf",
    glob="**/*.pdf",
    loader_cls=PyMuPDFLoader
)

pdf_documents = dir_loader.load()

print(f"📄 Loaded {len(pdf_documents)} documents")

# =========================
# SPLIT
# =========================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(
    pdf_documents
)

texts = [doc.page_content for doc in chunks]

print(f"✅ Split into {len(chunks)} chunks")

# =========================
# EMBEDDING MODEL
# =========================

print("Loading embedding model...")

embed_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

print("Generating embeddings...")

embeddings = embed_model.encode(texts)

# =========================
# CHROMADB
# =========================

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_or_create_collection(
    name="pdf_docs"
)

ids = [str(uuid.uuid4()) for _ in texts]

collection.add(
    ids=ids,
    documents=texts,
    embeddings=embeddings.tolist()
)

print("✅ Database created successfully")