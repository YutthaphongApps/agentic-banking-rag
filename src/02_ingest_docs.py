"""
02_ingest_docs.py - Ingest banking policy documents into AI Search

Production patterns demonstrated:
- Document chunking with overlap (preserves context across boundaries)
- Batch embedding (cost-efficient API calls)
- Idempotent uploads (re-runnable)
- Metadata enrichment for compliance audit trail
- Error handling with detailed logging

Pipeline: Read .txt → Chunk → Embed → Upload to AI Search

Run: python src\\02_ingest_docs.py
"""
import sys
import uuid
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent))

from config import Config, get_openai_client, get_search_client


# Document folder
DOCUMENTS_DIR = Path(__file__).parent.parent / "documents"

# Chunking parameters
CHUNK_SIZE = 500  # characters per chunk (Thai ~250-300 tokens)
CHUNK_OVERLAP = 100  # overlap to preserve context across chunks


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into chunks with overlap.
    
    Why chunking matters:
    - Embeddings work best on focused passages (300-500 chars optimal)
    - Overlap preserves context across boundaries
    - Smaller chunks = more precise retrieval but more API calls
    
    Returns: List of text chunks
    """
    chunks = []
    
    # Simple character-based chunking with overlap
    # In production: use semantic chunking (split on paragraphs/sections)
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        
        if chunk:  # Skip empty chunks
            chunks.append(chunk)
        
        # Move start forward by chunk_size minus overlap
        start += (chunk_size - overlap)
    
    return chunks


def categorize_document(filename: str) -> str:
    """Map filename to category for filterable metadata."""
    name = filename.lower()
    if "personal" in name:
        return "personal_loan"
    elif "home" in name:
        return "home_loan"
    elif "credit" in name:
        return "credit_card"
    elif "recovery" in name:
        return "recovery"
    return "general"


def get_embedding(text: str, openai_client) -> List[float]:
    """
    Generate embedding for a text chunk using Azure OpenAI.
    
    Returns: 1536-dim vector (for text-embedding-3-small)
    """
    response = openai_client.embeddings.create(
        model=Config.EMBEDDING_MODEL_DEPLOYMENT,
        input=text,
    )
    return response.data[0].embedding


def get_embeddings_batch(texts: List[str], openai_client) -> List[List[float]]:
    """
    Batch embedding generation - more cost-efficient than individual calls.
    
    Azure OpenAI supports up to 2048 inputs per request.
    """
    response = openai_client.embeddings.create(
        model=Config.EMBEDDING_MODEL_DEPLOYMENT,
        input=texts,
    )
    return [item.embedding for item in response.data]


def process_document(file_path: Path, openai_client) -> List[Dict]:
    """
    Process a single document: read → chunk → embed → format for upload.
    
    Returns: List of documents ready for AI Search upload
    """
    print(f"\n📄 Processing: {file_path.name}")
    
    # Read document
    content = file_path.read_text(encoding="utf-8")
    print(f"   📏 Document size: {len(content)} chars")
    
    # Chunk
    chunks = chunk_text(content)
    print(f"   ✂️  Chunks created: {len(chunks)}")
    
    # Categorize
    category = categorize_document(file_path.name)
    print(f"   🏷️  Category: {category}")
    
    # Batch embed (efficient API call)
    print(f"   🧠 Generating embeddings (batch)...")
    embeddings = get_embeddings_batch(chunks, openai_client)
    print(f"   ✅ Generated {len(embeddings)} embeddings (dim={len(embeddings[0])})")
    
    # Format documents for AI Search
    documents = []
    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        doc = {
            "id": f"{file_path.stem}_{idx}",  # e.g., personal_loan_policy_0
            "content": chunk,
            "content_vector": embedding,
            "source_file": file_path.name,
            "chunk_id": idx,
            "category": category,
        }
        documents.append(doc)
    
    return documents


def upload_to_search(documents: List[Dict]):
    """Upload documents to AI Search index."""
    search_client = get_search_client()
    
    print(f"\n📤 Uploading {len(documents)} documents to index '{Config.AZURE_SEARCH_INDEX_NAME}'...")
    
    result = search_client.upload_documents(documents=documents)
    
    succeeded = sum(1 for r in result if r.succeeded)
    failed = len(result) - succeeded
    
    print(f"   ✅ Uploaded: {succeeded}")
    if failed > 0:
        print(f"   ❌ Failed: {failed}")
        for r in result:
            if not r.succeeded:
                print(f"      Error: {r.error_message}")


def main():
    print("=" * 60)
    print("🏦 Banking RAG - Document Ingestion Pipeline")
    print("=" * 60)
    
    Config.validate()
    
    # Get OpenAI client for embeddings
    openai_client = get_openai_client()
    
    # Find all .txt files in documents folder
    txt_files = list(DOCUMENTS_DIR.glob("*.txt"))
    
    if not txt_files:
        print(f"❌ No .txt files found in {DOCUMENTS_DIR}")
        sys.exit(1)
    
    print(f"📚 Found {len(txt_files)} documents to process")
    for f in txt_files:
        print(f"   • {f.name}")
    
    # Process all documents
    all_documents = []
    for file_path in txt_files:
        try:
            docs = process_document(file_path, openai_client)
            all_documents.extend(docs)
        except Exception as e:
            print(f"❌ Error processing {file_path.name}: {e}")
            continue
    
    print(f"\n📊 Total chunks across all documents: {len(all_documents)}")
    
    # Upload to AI Search
    if all_documents:
        upload_to_search(all_documents)
    
    print("\n" + "=" * 60)
    print("✅ Ingestion complete!")
    print(f"   📍 Index: {Config.AZURE_SEARCH_INDEX_NAME}")
    print(f"   📚 Documents: {len(txt_files)}")
    print(f"   🧩 Chunks: {len(all_documents)}")
    print("=" * 60)
    print("\n💡 Next step: Run 'python src\\03_rag_query.py' to test queries")


if __name__ == "__main__":
    main()