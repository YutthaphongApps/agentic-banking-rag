# Supply via `export TF_VAR_subscription_id=...` or a gitignored *.tfvars file.
# No default on purpose — a real subscription GUID must never live in the repo.
variable "subscription_id" {
  description = "Target Azure subscription ID (set via env var or gitignored tfvars; never commit a real value)."
  type        = string
}

variable "location" {
  description = "Azure region for all resources in this configuration."
  type        = string
  default     = "swedencentral"
}

variable "project" {
  description = "Short project name, used as a prefix/label for resource naming and tagging."
  type        = string
  default     = "banking"
}

variable "environment" {
  description = "Deployment environment (e.g. lab, dev, prod). Used in tags and naming."
  type        = string
  default     = "lab"
}

variable "acr_name" {
  description = "Azure Container Registry name. Must be globally unique and alphanumeric only (5-50 chars, lowercase)."
  type        = string
  default     = "acrbankingdemo" # example — override with your own globally-unique name

  validation {
    condition     = can(regex("^[a-z0-9]{5,50}$", var.acr_name))
    error_message = "ACR name must be 5-50 chars, lowercase alphanumeric only."
  }
}

variable "tags" {
  description = "Extra tags merged on top of the common tags applied to every resource."
  type        = map(string)
  default     = {}
}

# ── Phase 5a: Key Vault + Workload Identity ──────────────────────────────────

variable "key_vault_name" {
  description = "Key Vault name. Globally unique, 3-24 chars, alphanumeric + dashes, must start with a letter."
  type        = string
  default     = "kv-banking-demo" # example — override with your own globally-unique name

  validation {
    condition     = can(regex("^[a-zA-Z][a-zA-Z0-9-]{1,22}[a-zA-Z0-9]$", var.key_vault_name))
    error_message = "Key Vault name must be 3-24 chars, start with a letter, alphanumeric/dashes, and not end with a dash."
  }
}

# The 4 runtime secrets pushed into Key Vault. Values are supplied via the
# gitignored secrets.auto.tfvars (copied from .env) — NEVER committed. The two
# *_api_key variables are marked sensitive so Terraform redacts them in plan/apply
# output and logs.
variable "azure_openai_endpoint" {
  description = "Azure OpenAI endpoint URL (stored in Key Vault as AZURE-OPENAI-ENDPOINT)."
  type        = string
}

variable "azure_openai_api_key" {
  description = "Azure OpenAI API key (stored in Key Vault as AZURE-OPENAI-API-KEY)."
  type        = string
  sensitive   = true
}

variable "azure_search_endpoint" {
  description = "Azure AI Search endpoint URL (stored in Key Vault as AZURE-SEARCH-ENDPOINT)."
  type        = string
}

variable "azure_search_api_key" {
  description = "Azure AI Search admin/query key (stored in Key Vault as AZURE-SEARCH-API-KEY)."
  type        = string
  sensitive   = true
}

# ── Phase 5b: Keyless RBAC ───────────────────────────────────────────────────
# Read-only references to PERSISTENT resources in a SEPARATE resource group.
# This Terraform never creates/modifies/destroys them — it only reads their IDs
# (via data sources) to scope role assignments for the workload managed identity.
# The defaults below are EXAMPLES — override with your own resource names.

variable "persistent_resource_group" {
  description = "RG holding the persistent Azure OpenAI + AI Search resources (read-only; NOT managed here)."
  type        = string
  default     = "<persistent-rg>" # example — override
}

variable "openai_account_name" {
  description = "Name of the Azure AI Services / OpenAI account the app uses (the AIServices kind, endpoint *.services.ai.azure.com)."
  type        = string
  default     = "<openai-resource>" # example — override
}

variable "search_service_name" {
  description = "Name of the Azure AI Search service the app queries."
  type        = string
  default     = "<search-service>" # example — override
}
