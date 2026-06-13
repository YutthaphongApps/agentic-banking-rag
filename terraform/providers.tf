terraform {
  required_version = ">= 1.5"

  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }

  # Local state for Phase 1. Remote state (Azure Storage backend) comes later.
  backend "local" {
    path = "terraform.tfstate"
  }
}

provider "azurerm" {
  features {}

  # Authentication is via Azure CLI (`az login`). The subscription is supplied
  # at runtime — NEVER hardcode a real subscription GUID in a public repo.
  # Set it via either:
  #   export ARM_SUBSCRIPTION_ID="<your-subscription-id>"   (read automatically)
  #   export TF_VAR_subscription_id="<your-subscription-id>" (the variable below)
  subscription_id = var.subscription_id
}
