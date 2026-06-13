output "resource_group_name" {
  description = "Name of the AKS resource group."
  value       = azurerm_resource_group.aks.name
}

output "acr_login_server" {
  description = "ACR login server hostname (use for docker tag/push and image references)."
  value       = azurerm_container_registry.acr.login_server
}

output "acr_id" {
  description = "Full resource ID of the ACR (use for AcrPull role assignments)."
  value       = azurerm_container_registry.acr.id
}

output "aks_cluster_name" {
  description = "Name of the AKS cluster."
  value       = azurerm_kubernetes_cluster.aks.name
}

output "aks_kube_config" {
  description = "Raw kubeconfig for the AKS cluster. Prefer `az aks get-credentials` (see aks_get_credentials_command) over consuming this directly."
  value       = azurerm_kubernetes_cluster.aks.kube_config_raw
  sensitive   = true
}

output "aks_get_credentials_command" {
  description = "Run this to merge cluster creds into your local kubeconfig."
  value       = "az aks get-credentials --resource-group ${azurerm_resource_group.aks.name} --name ${azurerm_kubernetes_cluster.aks.name}"
}

# ── Phase 5a: Workload Identity + Key Vault ──────────────────────────────────

output "workload_identity_client_id" {
  description = "Client ID of the workload managed identity. Put this in k8s/aks-wi/serviceaccount.yaml (azure.workload.identity/client-id annotation)."
  value       = azurerm_user_assigned_identity.workload.client_id
}

output "tenant_id" {
  description = "AAD tenant ID (DefaultAzureCredential / workload identity audience)."
  value       = data.azurerm_client_config.current.tenant_id
}

output "key_vault_uri" {
  description = "Key Vault URI. Set as AZURE_KEY_VAULT_URL in k8s/aks-wi/configmap.yaml so the app hydrates secrets from it at startup."
  value       = azurerm_key_vault.kv.vault_uri
}

output "oidc_issuer_url" {
  description = "AKS OIDC issuer URL (issuer of the federated identity credential)."
  value       = azurerm_kubernetes_cluster.aks.oidc_issuer_url
}
