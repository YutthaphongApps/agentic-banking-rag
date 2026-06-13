"""
01_create_index.py - Create Azure AI Search vector index for banking RAG

Production patterns demonstrated:
- Idempotent operations (safe to re-run)
- Vector + keyword + semantic search support
- Filterable metadata for compliance audit
- Type-safe schema definition

Run: python src\\01_create_index.py
"""
import sys
from pathlib import Path

# Add parent dir to path so we can import config
sys.path.insert(0, str(Path(__file__).parent))

from config import Config, get_search_index_client
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    HnswParameters,
    VectorSearchProfile,
    SemanticConfiguration,
    SemanticPrioritizedFields,
    SemanticField,
    SemanticSearch,
    VectorSearchAlgorithmMetric,
)


def build_index_schema(index_name: str) -> SearchIndex:
    """
    Define index schema for banking RAG.
    
    Fields:
    - id (key): Unique identifier per chunk
    - content: The text chunk content (searchable)
    - content_vector: Embedding vector for semantic search
    - source_file: Original document filename (filterable for citation)
    - chunk_id: Chunk number within document (for ordering)
    - category: Document category (personal_loan, home_loan, credit_card)
    """
    fields = [
        # Key field - unique per chunk
        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True,
            filterable=True,
        ),
        # Main content - searchable for keyword + vector
        SearchableField(
            name="content",
            type=SearchFieldDataType.String,
            searchable=True,
            analyzer_name="standard.lucene",  # Multi-language including Thai
        ),
        # Vector embedding field
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=Config.EMBEDDING_DIMENSIONS,
            vector_search_profile_name="hnsw-profile",
        ),
        # Metadata - filterable for citation + compliance
        SimpleField(
            name="source_file",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
            retrievable=True,
        ),
        SimpleField(
            name="chunk_id",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),
        SimpleField(
            name="category",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
            retrievable=True,
        ),
    ]
    
    # Vector search configuration with HNSW algorithm
    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name="hnsw-config",
                parameters=HnswParameters(
                    m=4,  # Bi-directional links per node
                    ef_construction=400,  # Higher = better recall, slower index
                    ef_search=500,  # Higher = better recall, slower query
                    metric=VectorSearchAlgorithmMetric.COSINE,
                ),
            )
        ],
        profiles=[
            VectorSearchProfile(
                name="hnsw-profile",
                algorithm_configuration_name="hnsw-config",
            )
        ],
    )
    
    # Semantic search configuration (for semantic ranker)
    semantic_config = SemanticConfiguration(
        name="banking-semantic-config",
        prioritized_fields=SemanticPrioritizedFields(
            content_fields=[SemanticField(field_name="content")],
        ),
    )
    
    semantic_search = SemanticSearch(configurations=[semantic_config])
    
    return SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic_search,
    )


def create_or_update_index():
    """Create AI Search index. Safe to re-run (idempotent)."""
    Config.validate()
    
    client = get_search_index_client()
    index_name = Config.AZURE_SEARCH_INDEX_NAME
    
    # Check if index exists
    existing_indexes = [idx.name for idx in client.list_indexes()]
    
    if index_name in existing_indexes:
        print(f"⚠️  Index '{index_name}' already exists.")
        response = input("    Delete and recreate? (y/N): ").strip().lower()
        if response == "y":
            client.delete_index(index_name)
            print(f"🗑️  Deleted existing index '{index_name}'")
        else:
            print("⏭️  Keeping existing index. Skipping creation.")
            return
    
    # Build + create index
    index_schema = build_index_schema(index_name)
    result = client.create_or_update_index(index_schema)
    
    print(f"✅ Index '{result.name}' created successfully")
    print(f"   📋 Fields: {len(result.fields)}")
    for field in result.fields:
        field_info = f"      - {field.name} ({field.type})"
        if hasattr(field, 'vector_search_dimensions') and field.vector_search_dimensions:
            field_info += f" [vector dims={field.vector_search_dimensions}]"
        print(field_info)
    print(f"   🔍 Vector search: HNSW + cosine similarity")
    print(f"   🧠 Semantic search: Configured")


if __name__ == "__main__":
    print("=" * 60)
    print("🏦 Banking RAG - Create AI Search Index")
    print("=" * 60)
    create_or_update_index()
    print("=" * 60)