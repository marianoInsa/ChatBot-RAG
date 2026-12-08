param(
  [string]$ResourceGroup = "rg-chatbot-rag-prod",
  [string]$Location = "brazilsouth",
  [string]$GitHubOwner = "marianoinsa",
  [string]$ImageTag = "latest",
  [string]$CorsOrigins = "https://chatbot-rag-ui.streamlit.app",
  [string]$GroqModel = "openai/gpt-oss-20b",
  [string]$GoogleModel = "gemini-flash-lite-latest",
  [int]$ApiMinReplicas = 0,
  [int]$ApiMaxReplicas = 2,
  [string]$GroqApiKey = "",
  [string]$GroqSecretName = "",
  [string]$GoogleApiKey = "",
  [string]$GoogleSecretName = "",
  [string]$ServiceApiToken = "",
  [string]$ServiceTokenSecretName = "",
  [int]$LlmRequestTimeoutSeconds = 25,
  [int]$RateLimitWindowSeconds = 60,
  [int]$RateLimitPublicRequests = 20,
  [int]$RateLimitServiceRequests = 60,
  [int]$RateLimitServiceClientRequests = 20
)

$ErrorActionPreference = "Stop"

foreach ($ns in @("Microsoft.App", "Microsoft.OperationalInsights", "Microsoft.ManagedIdentity")) {
  $state = az provider show --namespace $ns --query registrationState -o tsv
  if ($state -ne "Registered") {
    Write-Host "Registrando provider $ns..."
    az provider register --namespace $ns --wait | Out-Null
  }
}

Write-Host "Asegurando Resource Group $ResourceGroup en $Location..."
az group create --name $ResourceGroup --location $Location -o none

$ownerLc = $GitHubOwner.ToLowerInvariant()
$apiImage = "ghcr.io/${ownerLc}/chatbot-rag:${ImageTag}"
$templateFile = Join-Path $PSScriptRoot "main.bicep"

Write-Host "Desplegando infraestructura Bicep ($ImageTag)..."
$tmpParams = [System.IO.Path]::GetTempFileName()
try {
  @{
    location                         = @{ value = $Location }
    apiImage                         = @{ value = $apiImage }
    corsOrigins                      = @{ value = $CorsOrigins }
    groqModel                        = @{ value = $GroqModel }
    googleModel                      = @{ value = $GoogleModel }
    apiMinReplicas                   = @{ value = $ApiMinReplicas }
    apiMaxReplicas                   = @{ value = $ApiMaxReplicas }
    groqApiKey                       = @{ value = $GroqApiKey }
    groqSecretName                   = @{ value = $GroqSecretName }
    googleApiKey                     = @{ value = $GoogleApiKey }
    googleSecretName                 = @{ value = $GoogleSecretName }
    serviceApiToken                  = @{ value = $ServiceApiToken }
    serviceTokenSecretName           = @{ value = $ServiceTokenSecretName }
    llmRequestTimeoutSeconds         = @{ value = $LlmRequestTimeoutSeconds }
    rateLimitWindowSeconds           = @{ value = $RateLimitWindowSeconds }
    rateLimitPublicRequests          = @{ value = $RateLimitPublicRequests }
    rateLimitServiceRequests         = @{ value = $RateLimitServiceRequests }
    rateLimitServiceClientRequests   = @{ value = $RateLimitServiceClientRequests }
  } | ConvertTo-Json -Depth 4 | Set-Content -Path $tmpParams -Encoding UTF8

  $outputs = az deployment group create `
    --resource-group $ResourceGroup `
    --template-file $templateFile `
    --parameters "@$tmpParams" `
    --query "properties.outputs" `
    -o json | ConvertFrom-Json
} finally {
  Remove-Item -Path $tmpParams -Force -ErrorAction SilentlyContinue
}

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

[PSCustomObject]@{
  apiUrl          = $outputs.apiUrl.value
  apiFqdn         = $outputs.apiFqdn.value
  oidcClientId    = $outputs.oidcClientId.value
  oidcPrincipalId = $outputs.oidcPrincipalId.value
  environmentName = $outputs.environmentName.value
} | ConvertTo-Json
