targetScope = 'resourceGroup'

@description('Azure region for all resources')
param location string = resourceGroup().location

@description('Name prefix for resources')
param prefix string = 'chatbot-rag'

@description('GitHub owner/org for OIDC subject')
param githubOwner string = 'marianoInsa'

@description('GitHub repository name for OIDC subject')
param githubRepo string = 'ChatBot-RAG'

@description('Full GHCR image reference for API')
param apiImage string

@description('Comma-separated allowed CORS origins')
param corsOrigins string = 'https://chatbot-rag-ui.streamlit.app'

@description('Default Groq chat model ID')
param groqModel string = 'openai/gpt-oss-20b'

@description('Default Google Gemini chat model ID')
param googleModel string = 'gemini-flash-lite-latest'

@description('Minimum API replicas')
param apiMinReplicas int = 0

@description('Maximum API replicas')
param apiMaxReplicas int = 2

@secure()
@description('Optional Groq API key stored as Container App secret')
param groqApiKey string = ''

@description('Optional Container App secret name for Groq API key')
param groqSecretName string = ''

@secure()
@description('Optional Google Gemini API key stored as Container App secret')
param googleApiKey string = ''

@description('Optional Container App secret name for Google Gemini API key')
param googleSecretName string = ''

@secure()
@description('Optional shared service-to-service token stored as Container App secret')
param serviceApiToken string = ''

@description('Optional Container App secret name for shared service-to-service token')
param serviceTokenSecretName string = ''

@description('LLM provider request timeout in seconds')
param llmRequestTimeoutSeconds int = 25

@description('Rate limiter sliding window in seconds')
param rateLimitWindowSeconds int = 60

@description('Rate limit for public requests per window')
param rateLimitPublicRequests int = 20

@description('Rate limit for authenticated service requests per window')
param rateLimitServiceRequests int = 60

@description('Rate limit per X-Client-Id for authenticated service requests per window')
param rateLimitServiceClientRequests int = 20

var apiSecrets = concat(
  !empty(groqApiKey) && !empty(groqSecretName) ? [
    {
      name: groqSecretName
      value: groqApiKey
    }
  ] : [],
  !empty(googleApiKey) && !empty(googleSecretName) ? [
    {
      name: googleSecretName
      value: googleApiKey
    }
  ] : [],
  !empty(serviceApiToken) && !empty(serviceTokenSecretName) ? [
    {
      name: serviceTokenSecretName
      value: serviceApiToken
    }
  ] : []
)

var apiSecretEnv = concat(
  !empty(groqApiKey) && !empty(groqSecretName) ? [
    {
      name: 'GROQ_API_KEY'
      secretRef: groqSecretName
    }
  ] : [],
  !empty(googleApiKey) && !empty(googleSecretName) ? [
    {
      name: 'GOOGLE_API_KEY'
      secretRef: googleSecretName
    }
  ] : [],
  !empty(serviceApiToken) && !empty(serviceTokenSecretName) ? [
    {
      name: 'SERVICE_API_TOKEN'
      secretRef: serviceTokenSecretName
    }
  ] : []
)

resource logWorkspace 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${prefix}-logs'
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

resource managedEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${prefix}-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logWorkspace.properties.customerId
        sharedKey: logWorkspace.listKeys().primarySharedKey
      }
    }
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
  }
}

resource ghaIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${prefix}-gha-oidc'
  location: location
}

resource ficMain 'Microsoft.ManagedIdentity/userAssignedIdentities/federatedIdentityCredentials@2023-01-31' = {
  parent: ghaIdentity
  name: 'github-main'
  properties: {
    issuer: 'https://token.actions.githubusercontent.com'
    subject: 'repo:${githubOwner}/${githubRepo}:ref:refs/heads/main'
    audiences: [
      'api://AzureADTokenExchange'
    ]
  }
}

resource ficProduction 'Microsoft.ManagedIdentity/userAssignedIdentities/federatedIdentityCredentials@2023-01-31' = {
  parent: ghaIdentity
  name: 'github-env-production'
  dependsOn: [
    ficMain
  ]
  properties: {
    issuer: 'https://token.actions.githubusercontent.com'
    subject: 'repo:${githubOwner}/${githubRepo}:environment:Production'
    audiences: [
      'api://AzureADTokenExchange'
    ]
  }
}

var contributorRoleDefinitionId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  'b24988ac-6180-42a0-ab88-20f7382dd24c'
)

resource ghaContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(resourceGroup().id, ghaIdentity.id, 'contributor')
  properties: {
    roleDefinitionId: contributorRoleDefinitionId
    principalId: ghaIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource apiApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${prefix}-api'
  location: location
  properties: {
    managedEnvironmentId: managedEnv.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'http'
        allowInsecure: false
      }
      secrets: apiSecrets
    }
    template: {
      containers: [
        {
          name: 'api'
          image: apiImage
          resources: {
            cpu: json('1.0')
            memory: '2Gi'
          }
          env: concat([
            {
              name: 'APP_ENV'
              value: 'production'
            }
            {
              name: 'ENABLE_OLLAMA'
              value: 'false'
            }
            {
              name: 'CORS_ORIGINS'
              value: corsOrigins
            }
            {
              name: 'USER_AGENT'
              value: 'ChatBot-RAG'
            }
            {
              name: 'GROQ_MODEL'
              value: groqModel
            }
            {
              name: 'GOOGLE_MODEL'
              value: googleModel
            }
            {
              name: 'LLM_REQUEST_TIMEOUT_SECONDS'
              value: string(llmRequestTimeoutSeconds)
            }
            {
              name: 'RATE_LIMIT_WINDOW_SECONDS'
              value: string(rateLimitWindowSeconds)
            }
            {
              name: 'RATE_LIMIT_PUBLIC_REQUESTS'
              value: string(rateLimitPublicRequests)
            }
            {
              name: 'RATE_LIMIT_SERVICE_REQUESTS'
              value: string(rateLimitServiceRequests)
            }
            {
              name: 'RATE_LIMIT_SERVICE_CLIENT_REQUESTS'
              value: string(rateLimitServiceClientRequests)
            }
          ], apiSecretEnv)
          probes: [
            {
              type: 'Startup'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 10
              periodSeconds: 10
              failureThreshold: 24
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 5
              periodSeconds: 10
              failureThreshold: 6
            }
            {
              type: 'Liveness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 20
              periodSeconds: 30
              failureThreshold: 3
            }
          ]
        }
      ]
      scale: {
        minReplicas: apiMinReplicas
        maxReplicas: apiMaxReplicas
      }
    }
  }
}

output apiUrl string = 'https://${apiApp.properties.configuration.ingress.fqdn}'
output apiFqdn string = apiApp.properties.configuration.ingress.fqdn
output oidcClientId string = ghaIdentity.properties.clientId
output oidcPrincipalId string = ghaIdentity.properties.principalId
output environmentName string = managedEnv.name
