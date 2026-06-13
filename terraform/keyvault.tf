# ════════════════════════════════════════════════════════════════════════════
# Phase 5a: Key Vault + Workload Identity (federated) — replaces the imperative
# `kubectl create secret --from-env-file=.env` (which left the 4 keys in etcd
# as base64). Goal: no secret material lives in the cluster at all.
#
# Flow:
#   pod (SA banking-rag-sa) ──projected SA token──► Azure AD
#        ──federated credential trust──► AAD token for the user-assigned MI
#        ──"Key Vault Secrets User" RBAC──► reads the 4 secrets from Key Vault
#
# 🔴 COST: Key Vault standard is effectively free at this volume (~$0.03 / 10k
# operations); the daily cost driver is still the AKS node + Standard LB.
# ════════════════════════════════════════════════════════════════════════════

# Identity of whoever runs `terraform apply` (via `az login`). Used to (a) grant
# that principal write access so the azurerm_key_vault_secret resources below can
# be created, and (b) read tenant_id for the vault + outputs.
data "azurerm_client_config" "current" {}

# User-assigned managed identity DEDICATED to the workload (the FastAPI pod).
# Deliberately separate from the AKS *kubelet* identity (which only holds AcrPull):
# least privilege — the app identity can read Key Vault but cannot pull images,
# and vice versa. Its lifecycle is independent of the node pool.
resource "azurerm_user_assigned_identity" "workload" {
  name                = "id-banking-rag-workload"
  resource_group_name = azurerm_resource_group.aks.name
  location            = azurerm_resource_group.aks.location
  tags                = local.common_tags
}

# Key Vault holding the 4 runtime secrets (OpenAI + Search endpoints & keys).
resource "azurerm_key_vault" "kv" {
  name                = var.key_vault_name
  resource_group_name = azurerm_resource_group.aks.name
  location            = azurerm_resource_group.aks.location
  tenant_id           = data.azurerm_client_config.current.tenant_id
  sku_name            = "standard"

  # RBAC mode (modern practice) instead of legacy vault access policies:
  # permissions are Azure RBAC role assignments (see below), uniform with the
  # rest of the platform and manageable with PIM / least privilege.
  rbac_authorization_enabled = true

  # ⚠️ LAB SETTING. Soft-delete is always on and CANNOT be disabled (min 7-day
  # retention). purge_protection_enabled=false lets `terraform destroy` remove
  # the vault so the lab can return to $0; the azurerm provider's default
  # feature `recover_soft_deleted_key_vaults=true` then RECOVERS the soft-deleted
  # vault on the next apply if it is recreated with the same name within 7 days.
  # PRODUCTION: set purge_protection_enabled=true (irreversible) to prevent a
  # malicious/accidental purge of secrets, and use a dedicated, long-lived vault.
  purge_protection_enabled   = false
  soft_delete_retention_days = 7

  tags = local.common_tags
}

# ── RBAC ──────────────────────────────────────────────────────────────────
# The workload identity may READ secret values (get/list), nothing more.
resource "azurerm_role_assignment" "workload_kv_reader" {
  scope                = azurerm_key_vault.kv.id
  role_definition_name = "Key Vault Secrets User"
  principal_id         = azurerm_user_assigned_identity.workload.principal_id
}

# The terraform operator may WRITE secrets — required so the azurerm_key_vault_secret
# resources below can be created (in RBAC mode the data-plane write needs this role,
# the control-plane "Contributor" is not enough).
resource "azurerm_role_assignment" "deployer_kv_officer" {
  scope                = azurerm_key_vault.kv.id
  role_definition_name = "Key Vault Secrets Officer"
  principal_id         = data.azurerm_client_config.current.object_id
}

# ── Federated identity credential: binds MI ↔ K8s ServiceAccount ────────────
# subject MUST exactly match system:serviceaccount:<namespace>:<sa-name> of the
# pod's ServiceAccount (k8s/aks-wi/serviceaccount.yaml). audience is the fixed
# AAD token-exchange audience. issuer is this cluster's OIDC issuer.
resource "azurerm_federated_identity_credential" "workload" {
  # resource_group_name is intentionally omitted — deprecated in azurerm 4.x
  # (the identity id already encodes the RG) and removed in v5.
  name = "fic-banking-rag"
  # user_assigned_identity_id is the v5 name for the former `parent_id`.
  user_assigned_identity_id = azurerm_user_assigned_identity.workload.id
  audience                  = ["api://AzureADTokenExchange"]
  issuer                    = azurerm_kubernetes_cluster.aks.oidc_issuer_url
  subject                   = "system:serviceaccount:banking-rag:banking-rag-sa"
}

# ── The 4 secrets ───────────────────────────────────────────────────────────
# Values come from variables (secrets.auto.tfvars, gitignored) — never hardcoded
# or committed. Key Vault secret names allow only [0-9a-zA-Z-], so we use dashes;
# app/config.py maps each dashed name back to its UPPER_SNAKE env var.
# depends_on the RBAC role: without it the data-plane write can race AAD
# propagation and 403 on the first apply.
resource "azurerm_key_vault_secret" "openai_endpoint" {
  name         = "AZURE-OPENAI-ENDPOINT"
  value        = var.azure_openai_endpoint
  key_vault_id = azurerm_key_vault.kv.id
  depends_on   = [azurerm_role_assignment.deployer_kv_officer]
}

resource "azurerm_key_vault_secret" "openai_api_key" {
  name         = "AZURE-OPENAI-API-KEY"
  value        = var.azure_openai_api_key
  key_vault_id = azurerm_key_vault.kv.id
  depends_on   = [azurerm_role_assignment.deployer_kv_officer]
}

resource "azurerm_key_vault_secret" "search_endpoint" {
  name         = "AZURE-SEARCH-ENDPOINT"
  value        = var.azure_search_endpoint
  key_vault_id = azurerm_key_vault.kv.id
  depends_on   = [azurerm_role_assignment.deployer_kv_officer]
}

resource "azurerm_key_vault_secret" "search_api_key" {
  name         = "AZURE-SEARCH-API-KEY"
  value        = var.azure_search_api_key
  key_vault_id = azurerm_key_vault.kv.id
  depends_on   = [azurerm_role_assignment.deployer_kv_officer]
}
