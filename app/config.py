"""
app/config.py - Production configuration using Pydantic Settings

Pattern: Single source of truth for all config.
- Loads from .env file
- Validates at startup (fail-fast)
- Type-safe (Pydantic)
- Supports environment-specific overrides (dev/staging/prod)
"""
import logging
import os
from pathlib import Path
from typing import List, Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).parent.parent

logger = logging.getLogger(__name__)

# Key Vault secret name (dash-only charset) → process env var the app/pydantic
# already expects. Mirrors the names created in terraform/keyvault.tf.
_KEY_VAULT_SECRET_MAP = {
    "AZURE-OPENAI-ENDPOINT": "AZURE_OPENAI_ENDPOINT",
    "AZURE-OPENAI-API-KEY": "AZURE_OPENAI_API_KEY",
    "AZURE-SEARCH-ENDPOINT": "AZURE_SEARCH_ENDPOINT",
    "AZURE-SEARCH-API-KEY": "AZURE_SEARCH_API_KEY",
}


def _hydrate_from_key_vault() -> None:
    """Phase 5a: in AKS, pull the 4 secrets from Key Vault into os.environ before
    Settings() reads them — so no secret is stored in the cluster (no K8s Secret
    / etcd, no mounted file).

    Activated only when AZURE_KEY_VAULT_URL is set (injected via the aks-wi
    ConfigMap). When it is unset — local dev, the kind/aks non-WI deployments,
    tests — this is a no-op and config falls back to the .env file / plain env
    vars exactly as before (fully backward compatible).

    Auth uses DefaultAzureCredential, which transparently uses the Workload
    Identity federated token in-cluster (AZURE_CLIENT_ID / AZURE_FEDERATED_TOKEN_FILE
    injected by the AKS webhook) and az-cli / managed identity / env elsewhere.
    Existing env vars are never overwritten, so an explicit override still wins.
    """
    kv_url = os.environ.get("AZURE_KEY_VAULT_URL")
    if not kv_url:
        return

    # Imported lazily so the azure-identity / azure-keyvault-secrets deps are only
    # needed where Key Vault is actually used (not for local .env runs).
    from azure.identity import DefaultAzureCredential
    from azure.keyvault.secrets import SecretClient

    logger.info("Hydrating secrets from Key Vault: %s", kv_url)
    client = SecretClient(vault_url=kv_url, credential=DefaultAzureCredential())
    for secret_name, env_name in _KEY_VAULT_SECRET_MAP.items():
        if os.environ.get(env_name):
            continue  # explicit env/.env value wins; don't override
        os.environ[env_name] = client.get_secret(secret_name).value
    logger.info("Key Vault hydration complete (%d secrets)", len(_KEY_VAULT_SECRET_MAP))


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""
    
    # ───────── App Metadata ─────────
    app_name: str = "Banking Recovery Assistant"
    app_version: str = "1.0.0"
    environment: Literal["dev", "staging", "prod"] = "dev"
    
    # ───────── Azure OpenAI ─────────
    azure_openai_endpoint: str
    # Phase 5b: API keys are now OPTIONAL. When absent, the app authenticates
    # with a Managed Identity AAD token (DefaultAzureCredential) instead — see
    # rag_service.py. Local dev / the aks-wi (Key Vault) variant still supply a
    # key via .env / KV and take the key path. Required→Optional so Settings()
    # no longer fails to start in the fully keyless (no-key) deployment.
    azure_openai_api_key: Optional[str] = None
    azure_openai_api_version: str = "2024-10-21"
    chat_model_deployment: str = "gpt-5-mini"
    embedding_model_deployment: str = "text-embedding-3-small"

    # ───────── Azure AI Search ─────────
    azure_search_endpoint: str
    azure_search_api_key: Optional[str] = None  # Phase 5b: optional (see above)
    azure_search_index_name: str = "banking-policy-index"
    
    # ───────── RAG Behavior ─────────
    top_k_results: int = 5
    enable_hybrid_search: bool = True
    enable_semantic_ranking: bool = True
    confidence_threshold: float = 1.5
    embedding_dimensions: int = 1536

    # ───────── Recovery dialogue (Week 3) ─────────
    # Escalation thresholds for the recovery state machine (app/services/state_machine).
    recovery_max_turns: int = 12             # hand off after this many turns
    recovery_unknown_intent_limit: int = 2   # clarify attempts before handoff
    recovery_max_guard_hits: int = 2         # repeated secret/injection → handoff
    recovery_context_limit: int = 2          # slot re-ask attempts before default/escalate (BUG A)
    recovery_clarify_limit: int = 4          # targeted clarification turns before escalate

    # ───────── Agentic tool calling (Week 4) ─────────
    # The recovery RECOMMEND_SOP state runs a ReAct tool loop (app/services/agent_loop)
    # over the mock banking tools. Disable to fall back to plain grounded generation
    # (backward-compatible behaviour). max_tool_iterations caps the LLM↔tool rounds
    # per turn (cost/latency + anti-infinite-loop); hitting the cap forces a handoff.
    enable_agentic_tools: bool = True
    max_tool_iterations: int = 3
    
    # ───────── Generation ─────────
    max_completion_tokens: int = 4000
    
    # ───────── Server ─────────
    server_host: str = "0.0.0.0"
    server_port: int = 8000
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ───────── Observability / CORS ─────────
    # Header carrying a client-supplied correlation ID; echoed back on the response.
    request_id_header: str = "X-Request-ID"
    # CORS allow-list. Defaults to "*" for dev; set a real origin list in prod.
    # From .env, pass JSON, e.g. CORS_ALLOW_ORIGINS=["https://app.bank.co.th"].
    cors_allow_origins: List[str] = ["*"]
    
    # Load from .env at project root
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore unrelated env vars
    )


# Singleton instance — import this everywhere.
# Hydrate from Key Vault first (no-op unless AZURE_KEY_VAULT_URL is set) so the
# required azure_* fields below can be satisfied without a .env file in AKS.
_hydrate_from_key_vault()
settings = Settings()


if __name__ == "__main__":
    # Self-test
    print(f"✅ Settings loaded")
    print(f"   Environment:       {settings.environment}")
    print(f"   Chat model:        {settings.chat_model_deployment}")
    print(f"   Embedding model:   {settings.embedding_model_deployment}")
    print(f"   Search index:      {settings.azure_search_index_name}")
    print(f"   Top K:             {settings.top_k_results}")
    print(f"   Confidence thr:    {settings.confidence_threshold}")
    print(f"   Server:            {settings.server_host}:{settings.server_port}")