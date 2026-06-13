# ════════════════════════════════════════════════════════════════════════════
# Phase 5b: Keyless RBAC — drop API keys entirely (even from Key Vault).
#
# Evolves Phase 5a ("MI reads API keys from Key Vault") into "MI holds data-plane
# RBAC directly on Azure OpenAI + AI Search". The pod authenticates to both
# backends with its Workload Identity AAD token; there is no API key anywhere —
# not in etcd, not in Key Vault, not in env.
#
#   pod (SA banking-rag-sa) ──WI federated token──► AAD
#        ──"Cognitive Services OpenAI User"──► Azure OpenAI data plane
#        ──"Search Index Data Reader"────────► Azure AI Search data plane
#
# The Phase 5a Key Vault + secrets are intentionally KEPT (additive) so the
# aks-wi variant still works — this file only ADDS data sources + role
# assignments. The keyless k8s variant simply doesn't set AZURE_KEY_VAULT_URL.
#
# ⚠️ SAFETY — these data sources reference PERSISTENT resources in a separate
# resource group. `data` blocks are READ-ONLY: Terraform never creates,
# updates, imports, or destroys them. The role_assignment resources below ARE in
# this state and are scoped TO those resources, but `terraform destroy` removes
# only the role assignments (the grants), never the OpenAI/Search resources.
#
# PREREQUISITE (done out-of-band via az cli, NOT here — so TF never manages the
# persistent Search service): the Search service must allow AAD auth. It was
# switched to "Both" mode (key + RBAC), non-destructively:
#   az search service update --name <your-search-service> \
#     --resource-group <your-persistent-rg> \
#     --auth-options aadOrApiKey --aad-auth-failure-mode http403
# ════════════════════════════════════════════════════════════════════════════

# Azure OpenAI / AI Services account (kind=AIServices) the app calls. NOTE there
# are two cognitive accounts in the persistent RG; this is the one the app's
# endpoint (*.services.ai.azure.com) points at — the AIServices-kind account.
data "azurerm_cognitive_account" "openai" {
  name                = var.openai_account_name
  resource_group_name = var.persistent_resource_group
}

data "azurerm_search_service" "search" {
  name                = var.search_service_name
  resource_group_name = var.persistent_resource_group
}

# Grant the WORKLOAD identity (reused from Phase 5a) data-plane read/inference on
# each backend. "Cognitive Services OpenAI User" allows chat + embeddings calls
# (not management); "Search Index Data Reader" allows querying documents (not
# writing/managing the index). Least privilege for a read-only RAG query path.
resource "azurerm_role_assignment" "workload_openai_user" {
  scope                = data.azurerm_cognitive_account.openai.id
  role_definition_name = "Cognitive Services OpenAI User"
  principal_id         = azurerm_user_assigned_identity.workload.principal_id
}

resource "azurerm_role_assignment" "workload_search_reader" {
  scope                = data.azurerm_search_service.search.id
  role_definition_name = "Search Index Data Reader"
  principal_id         = azurerm_user_assigned_identity.workload.principal_id
}
