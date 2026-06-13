"""
config.py - Configuration loader with validation
Production pattern: Centralized config, fail-fast on missing values
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.core.credentials import AzureKeyCredential

# Load .env from project root
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Config:
    """Centralized configuration with validation."""
    
    # Azure OpenAI
    AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
    AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
    AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    CHAT_MODEL_DEPLOYMENT = os.getenv("CHAT_MODEL_DEPLOYMENT", "gpt-5-mini")
    EMBEDDING_MODEL_DEPLOYMENT = os.getenv("EMBEDDING_MODEL_DEPLOYMENT", "text-embedding-3-small")
    
    # Azure AI Search
    AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
    AZURE_SEARCH_API_KEY = os.getenv("AZURE_SEARCH_API_KEY")
    AZURE_SEARCH_INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME", "banking-policy-index")
    
    # Application
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))
    ENABLE_HYBRID_SEARCH = os.getenv("ENABLE_HYBRID_SEARCH", "true").lower() == "true"
    ENABLE_SEMANTIC_RANKING = os.getenv("ENABLE_SEMANTIC_RANKING", "true").lower() == "true"
    
    # Constants for embedding
    EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small
    
    @classmethod
    def validate(cls):
        """Validate required config. Fail fast in production pattern."""
        required = {
            "AZURE_OPENAI_ENDPOINT": cls.AZURE_OPENAI_ENDPOINT,
            "AZURE_OPENAI_API_KEY": cls.AZURE_OPENAI_API_KEY,
            "AZURE_SEARCH_ENDPOINT": cls.AZURE_SEARCH_ENDPOINT,
            "AZURE_SEARCH_API_KEY": cls.AZURE_SEARCH_API_KEY,
        }
        missing = [k for k, v in required.items() if not v]
        if missing:
            print(f"❌ Missing required environment variables: {missing}")
            print(f"   Check your .env file at: {PROJECT_ROOT / '.env'}")
            sys.exit(1)
        print("✅ Configuration validated")


def get_openai_client() -> AzureOpenAI:
    """Get Azure OpenAI client (for chat + embedding)."""
    return AzureOpenAI(
        azure_endpoint=Config.AZURE_OPENAI_ENDPOINT,
        api_key=Config.AZURE_OPENAI_API_KEY,
        api_version=Config.AZURE_OPENAI_API_VERSION,
    )


def get_search_index_client() -> SearchIndexClient:
    """Get Azure AI Search index management client (for create/delete index)."""
    return SearchIndexClient(
        endpoint=Config.AZURE_SEARCH_ENDPOINT,
        credential=AzureKeyCredential(Config.AZURE_SEARCH_API_KEY),
    )


def get_search_client(index_name: str = None) -> SearchClient:
    """Get Azure AI Search client for an index (for query + upload docs)."""
    return SearchClient(
        endpoint=Config.AZURE_SEARCH_ENDPOINT,
        index_name=index_name or Config.AZURE_SEARCH_INDEX_NAME,
        credential=AzureKeyCredential(Config.AZURE_SEARCH_API_KEY),
    )


if __name__ == "__main__":
    # Self-test
    Config.validate()
    print(f"📍 Project root: {PROJECT_ROOT}")
    print(f"🤖 Chat model: {Config.CHAT_MODEL_DEPLOYMENT}")
    print(f"🧠 Embedding model: {Config.EMBEDDING_MODEL_DEPLOYMENT}")
    print(f"🔍 Search index: {Config.AZURE_SEARCH_INDEX_NAME}")
    print(f"📊 Top K: {Config.TOP_K_RESULTS}")
    print(f"🔀 Hybrid search: {Config.ENABLE_HYBRID_SEARCH}")