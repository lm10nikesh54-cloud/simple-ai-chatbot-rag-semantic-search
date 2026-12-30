
"""RAG implementation using Sentence Transformers and semantic search."""

from io import BytesIO
import re
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader


# --------------------------------------------------
# 1. LOAD EMBEDDING MODEL
# --------------------------------------------------

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the embedding model only once."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


# --------------------------------------------------
# 2. EXTRACT TEXT FROM DOCUMENTS
# --------------------------------------------------

def extract_text(uploaded_file):
    """Read text from an uploaded TXT or PDF file."""

    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if filename.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        reader = PdfReader(BytesIO(file_bytes))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    return ""


# --------------------------------------------------
# 3. SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def split_into_chunks(text, chunk_size=1000, overlap=200):
    """Split text into overlapping character chunks."""

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# 4. BUILD SEMANTIC KNOWLEDGE BASE
# --------------------------------------------------

def build_knowledge_base(uploaded_files):
    """Extract, split, and create semantic embeddings."""

    chunks = []

    for uploaded_file in uploaded_files:
        text = extract_text(uploaded_file)

        for chunk_number, chunk in enumerate(
            split_into_chunks(text), start=1
        ):
            chunks.append({
                "text": chunk,
                "source": uploaded_file.name,
                "chunk": chunk_number
            })

    if not chunks:
        return [], None, "No readable text was found in the uploaded documents."

    # Load embedding model
    embedding_model = get_embedding_model()

    # Convert document chunks into semantic embeddings
    document_embeddings = embedding_model.encode(
        [item["text"] for item in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # Store embeddings and original chunks
    knowledge_base = {
        "chunks": chunks,
        "document_embeddings": document_embeddings
    }

    return knowledge_base, len(chunks), None


# --------------------------------------------------
# 5. SEMANTIC SEARCH / RETRIEVAL
# --------------------------------------------------

def retrieve_relevant_chunks(question, knowledge_base, top_k=5):
    """Retrieve relevant document chunks using semantic similarity."""

    if not knowledge_base:
        return []

    embedding_model = get_embedding_model()

    # Convert user question into an embedding
    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Calculate cosine similarity
    scores = cosine_similarity(
        question_embedding,
        knowledge_base["document_embeddings"]
    ).flatten()

    # Get the most relevant chunks
    best_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in best_indices:
        result = knowledge_base["chunks"][index].copy()
        result["score"] = float(scores[index])
        results.append(result)

    return results


