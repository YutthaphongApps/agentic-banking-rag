locals {
  # Applied to every resource (DRY). Caller can extend via var.tags.
  common_tags = merge(
    {
      project     = var.project
      environment = var.environment
      managed_by  = "terraform"
    },
    var.tags,
  )
}

# Dedicated resource group for the AKS track, kept separate from the
# persistent RG (OpenAI / AI Search / Storage / AppInsights)
# so its lifecycle can be torn down independently.
resource "azurerm_resource_group" "aks" {
  name     = "rg-banking-aks"
  location = var.location
  tags     = local.common_tags
}

# Container registry for the banking-rag image. Basic tier is enough for the lab.
# admin_enabled = false → no admin user/password; AKS will pull via managed identity (AcrPull).
resource "azurerm_container_registry" "acr" {
  name                = var.acr_name
  resource_group_name = azurerm_resource_group.aks.name
  location            = azurerm_resource_group.aks.location
  sku                 = "Basic"
  admin_enabled       = false
  tags                = local.common_tags
}

# ──────────────────────────────────────────────────────────────────────────
# Phase 2: AKS cluster + AcrPull
#
# 🔴 COST: AKS control plane is free (Free tier), but the node VM + the
# Standard Load Balancer + managed disk + public IP that AKS provisions
# automatically cost ~$3-5/day. RUN `terraform destroy` AFTER TESTING.
# ──────────────────────────────────────────────────────────────────────────

# Pull the latest stable (non-preview) Kubernetes version available in this region,
# so we don't pin a version that later goes out of support.
data "azurerm_kubernetes_service_versions" "current" {
  location        = var.location
  include_preview = false
}

resource "azurerm_kubernetes_cluster" "aks" {
  name                = "aks-banking-lab"
  resource_group_name = azurerm_resource_group.aks.name
  location            = azurerm_resource_group.aks.location
  dns_prefix          = "aks-banking"
  kubernetes_version  = data.azurerm_kubernetes_service_versions.current.latest_version

  default_node_pool {
    name       = "default"
    node_count = 1
    # ⚠️ POC SIZING — Standard_B2s_v2 (2 vCPU / 8GB, burstable) is a cheap VM for
    # the lab, and node_count = 1 is a single point of failure (NOT HA). Deliberate
    # to keep lab cost minimal.
    # NOTE: the original B-series (Standard_B2s) is NOT offered in Sweden Central —
    # only the v2 family is, hence B2s_v2. Burstable = CPU runs on credits and gets
    # throttled to baseline under sustained load; fine for demo-style single queries.
    #
    # PRODUCTION UPGRADE PATH:
    #   - vm_size: Standard_D2s_v5 / D4s_v5 (non-burstable, predictable perf)
    #   - replace node_count with autoscaling:
    #       enable_auto_scaling = true, min_count = 2, max_count = 5
    #   - spread across availability zones (zones = ["1","2","3"]) for HA
    #   - separate system vs user node pools
    vm_size = "Standard_B2s_v2"

    # Declare the rolling-upgrade surge explicitly. Azure populates this block
    # server-side with max_surge="10%" by default; without declaring it here,
    # every `terraform plan` shows a perpetual in-place diff trying to null it.
    # 10% (rounds up to 1 extra node) is the AKS default; bump for faster prod
    # node-image upgrades.
    upgrade_settings {
      max_surge = "10%"
    }
  }

  # SystemAssigned managed identity (no service principal to create/rotate secrets for).
  identity {
    type = "SystemAssigned"
  }

  # ── Phase 5a: Workload Identity (federated) ──
  # oidc_issuer_enabled exposes an OIDC issuer URL whose JWKS Azure AD trusts;
  # workload_identity_enabled installs the mutating webhook that projects a
  # ServiceAccount token into labelled pods and injects AZURE_CLIENT_ID /
  # AZURE_TENANT_ID / AZURE_FEDERATED_TOKEN_FILE / AZURE_AUTHORITY_HOST.
  # Together they let a pod exchange its SA token for an AAD token of a
  # user-assigned identity — no client secret/key stored in the cluster.
  # This is the supported model; aad-pod-identity is deprecated (retired 2025).
  oidc_issuer_enabled       = true
  workload_identity_enabled = true

  # Azure CNI in Overlay mode: pods get IPs from an overlay CIDR instead of the
  # node subnet, so we don't exhaust subnet IPs. Modern AKS default; kubenet is
  # being retired (Mar 2028).
  network_profile {
    network_plugin      = "azure"
    network_plugin_mode = "overlay"
  }

  # ── Phase 5c: managed NGINX ingress (AKS app-routing addon) ──
  # Declarative ingress controller that ships with the cluster: one
  # `terraform apply` builds it, `terraform destroy` removes it — no separate
  # helm release to install/clean up (matches the destroy/recreate-often lab).
  # dns_zone_ids = [] → controller only, no Azure DNS integration (DNS is managed
  # manually in Cloudflare; TLS via cert-manager + Let's Encrypt, not the addon's
  # Key Vault cert feature). Exposes a Standard LB public IP; ingressClassName is
  # `webapprouting.kubernetes.azure.com` (controller lives in ns app-routing-system).
  web_app_routing {
    dns_zone_ids = []
  }

  tags = local.common_tags
}

# Let the AKS kubelet identity pull images from our ACR without admin creds.
# skip_service_principal_aad_check avoids spurious failures from AAD replication
# lag when the just-created managed identity isn't visible to RBAC yet.
resource "azurerm_role_assignment" "aks_acr_pull" {
  scope                            = azurerm_container_registry.acr.id
  role_definition_name             = "AcrPull"
  principal_id                     = azurerm_kubernetes_cluster.aks.kubelet_identity[0].object_id
  skip_service_principal_aad_check = true
}
