#!/usr/bin/env bash
set -euo pipefail

# Deploy YT Clean Colab Wake Controller to Azure Container Apps (Consumption, minReplicas=0, maxReplicas=1).
# Usage:
#   export COLAB_TOKEN_B64="$(python3 ../scripts/export_colab_token.py)"
#   export APP_ACCESS_KEY="choose-a-strong-passcode"
#   ./deploy-azure.sh

RESOURCE_GROUP="${AZURE_RESOURCE_GROUP:-ytclean-rg}"
LOCATION="${AZURE_LOCATION:-eastus}"
STORAGE_ACCOUNT="${AZURE_STORAGE_ACCOUNT:-ytcleanstate$RANDOM}"
ACA_ENV="${AZURE_ACA_ENV:-ytclean-env}"
APP_NAME="${AZURE_APP_NAME:-ytclean-wake}"
IDLE_SEC="${COLAB_IDLE_TIMEOUT_SEC:-720}"
GPU_TIER="${COLAB_GPU_TIER:-L4}"
ALLOWED_ORIGINS="${ALLOWED_ORIGINS:-https://yt-clean.mqrin.workers.dev,http://localhost:5173}"
INTERNAL_SECRET="${INTERNAL_SECRET:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')}"

: "${COLAB_TOKEN_B64:?Set COLAB_TOKEN_B64 first (see scripts/export_colab_token.py)}"
: "${APP_ACCESS_KEY:?Set APP_ACCESS_KEY (shared passcode for your 1-5 users)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "1/4 Ensuring Azure Resource Group & Storage Account..."
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none
az storage account create \
  --name "$STORAGE_ACCOUNT" \
  --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --sku Standard_LRS \
  --kind StorageV2 \
  --min-tls-version TLS1_2 \
  --output none

STORAGE_CONN="$(az storage account show-connection-string \
  --name "$STORAGE_ACCOUNT" \
  --resource-group "$RESOURCE_GROUP" \
  --query connectionString -o tsv)"

echo "2/4 Ensuring Azure Container Apps Environment ($ACA_ENV)..."
az containerapp env create \
  --name "$ACA_ENV" \
  --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --output none

echo "3/4 Building & deploying Container App ($APP_NAME, min=0 max=1)..."
az containerapp up \
  --name "$APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --environment "$ACA_ENV" \
  --source "$SCRIPT_DIR" \
  --ingress external \
  --target-port 8080 \
  --output none

az containerapp update \
  --name "$APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --min-replicas 0 \
  --max-replicas 1 \
  --cpu 0.25 \
  --memory 0.5Gi \
  --set-env-vars \
    "COLAB_TOKEN_B64=$COLAB_TOKEN_B64" \
    "APP_ACCESS_KEY=$APP_ACCESS_KEY" \
    "INTERNAL_SECRET=$INTERNAL_SECRET" \
    "AZURE_STORAGE_CONNECTION_STRING=$STORAGE_CONN" \
    "COLAB_GPU_TIER=$GPU_TIER" \
    "COLAB_IDLE_TIMEOUT_SEC=$IDLE_SEC" \
    "ALLOWED_ORIGINS=$ALLOWED_ORIGINS" \
  --output none

FQDN="$(az containerapp show --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" --query properties.configuration.ingress.fqdn -o tsv)"
echo "4/4 Deployed!"
echo "Controller URL : https://$FQDN"
echo "Access Key     : $APP_ACCESS_KEY"
