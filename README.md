# ChatBot RAG

[![CI/CD Pipeline](https://github.com/marianoInsa/ChatBot-RAG/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/marianoInsa/ChatBot-RAG/actions/workflows/ci-cd.yml)

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Pytest](https://img.shields.io/badge/pytest-009791?style=for-the-badge&logo=pytest&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-121212?style=for-the-badge&logo=chainlink&logoColor=white)
![Azure](https://img.shields.io/badge/azure-%230072C6.svg?style=for-the-badge&logo=microsoftazure&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/github%20actions-%232671E5.svg?style=for-the-badge&logo=githubactions&logoColor=white)

## Description

The chatbot leverages **LangChain**, **FastAPI**, and a Multi-LLM architecture (**Ollama**, **Groq**, **Gemini**) to answer questions based on web documents, PDF, and Markdown files using RAG (Retrieval-Augmented Generation).

The solution is fully containerized using **Docker**, allowing for seamless hybrid deployment: a lightweight, non-root production image for **Azure Container Apps** and a full version with local LLMs (LLaMa 2) for local development, with a **Streamlit** interface hosted on **Streamlit Community Cloud**. The architecture focuses on modularity, efficient information retrieval using **FAISS**, and "Lazy Loading" strategies for resource optimization.

- **UI (Streamlit):** [chatbot-rag-ui.streamlit.app](https://chatbot-rag-ui.streamlit.app/)
- **API (Azure Container Apps):** Configured via `API_URL` in Streamlit Community Cloud secrets.

## Technologies Used

- **LangChain**: Framework for integrating Large Language Models (LLMs) and building RAG chains.
- **FastAPI**: High-performance framework for exposing the chatbot's REST API.
- **Pytest**: Framework for testing the application.
- **Streamlit**: Python-native UI framework used for the frontend, hosted on Streamlit Community Cloud.
- **Ollama**: Local server for hosting the LLaMa 2 model (offline privacy-focused capability).
- **Groq & Gemini**: Cloud-based LLM providers for high-speed inference in deployed environments.
- **FAISS**: VectorStore for efficient similarity search and information retrieval.
- **HuggingFace**: Used for generating embeddings locally.
- **Docker**: Containerization of services (API + Ollama) for seamless deployment.
- **GitHub Actions**: CI/CD automation for SAST (Semgrep), linting (Ruff), 5-layer testing & security checks, publishing to **GHCR**, and deploying to Azure with OIDC.
- **Azure Container Apps**: Cloud platform used for the API backend deployment (provisioned with Bicep in `infra/`).
- **Streamlit Community Cloud**: Free hosting platform for the Streamlit frontend.

## Key Features

- **RAG Architecture**: Uses hybrid retrieval (**FAISS** MMR + LangChain **BM25Retriever** with NLTK Spanish preprocessing fused via **EnsembleRetriever** RRF), structure-aware chunking with deduplication, and strict grounding rules to answer based strictly on the provided corpus.
- **Multi-Model Support**: Users can switch between Ollama (Local), Groq, and Gemini.
- **Verifiable Citations**: `/api/chat` and `/rag/invoke` return deduplicated `sources` (`source`, `source_type`, 1-based `page`, `title`) without exposing local absolute paths; `streamlit_app.py` renders them in a collapsible `Fuentes (N)` expander.
- **Resilient Data Ingestion Pipeline**: Atomic staging + swap rebuilds (`DataIngestionService.vectorize`) with fail-closed validation across all 9 sources, 429 retry/backoff in `WebLoader`, cache-first HuggingFace embeddings, and externalized configuration via `.env.example`.
- **Interactive UI**: Streamlit-based interface with sidebar configuration and a full chat experience.
- **Design Patterns**: Implements the **Factory Pattern** for scalable model integration (dynamic selection of LLMs and Embeddings) and the **Service Layer Pattern** to strictly decouple business logic from the API endpoints.
- **CI/CD Pipeline**: Automated testing, building and deploying the application using GitHub Actions.

## RAG Evaluation

Offline evaluation with a frozen 15-case golden set (v4.0), an LLM judge from a different provider, and per-case plus aggregate reports covering **Context Recall**, **Faithfulness**, **Answer Relevance**, and **Abstention Accuracy**. Manual execution only; it does not run in CI and does not change the chatbot API.

Metrics are strictly partitioned between **answerable** cases (12) and **out-of-scope (OOS)** cases (3) to avoid inverted scoring on refusals:

- **Context Recall** *(answerable — 12 cases)*:

  $$\text{Context Recall} = \frac{\text{Reference claims supported by retrieved context}}{\text{Total reference claims}}$$

  Measures whether the retrieved context contains the factual evidence required by the reference answer.

- **Faithfulness** *(answerable — 12 cases)*:

  $$\text{Faithfulness} = \frac{\text{Response claims supported by retrieved context}}{\text{Total response claims}}$$

  Measures grounding of the generated response against the retrieved context (`1.0` when a pure refusal makes zero factual claims).

- **Answer Relevance** *(answerable — 12 cases)*:

  $$\text{Answer Relevance} = \frac{1}{N}\sum_{i=1}^{N} \cos\left(E(q), E(q_i)\right)$$

  Reconstructs $N = 3$ synthetic questions from the generated response in a single structured LLM call and averages cosine similarity (`[-1, 1]`) against the original question using Gemini (`models/gemini-embedding-001`) or local HuggingFace embeddings; non-committal refusals score `0.0`.

- **Abstention Accuracy** *(out-of-scope — 3 cases)*:

  $$\text{Abstention Accuracy} = \frac{\text{Strict OOS refusals passed}}{\text{Total OOS cases}}$$

  Binary strict check (`target: 3/3`) verifying the chatbot declines out-of-scope queries without fabricating facts or misattributing external services to Hermanos Jota; the three RAG metrics are `null` on OOS cases.

Latest v4.0 baseline ([evals/baselines/2026-12-16-v4.json](evals/baselines/2026-12-16-v4.json)): `Context Recall: 1.0`, `Faithfulness: 0.9722`, `Answer Relevance: 0.9413`, `Abstention Accuracy: 2/3` (`0` judge/generation errors). See [docs/evaluacion.md](docs/evaluacion.md) for setup, CLI options, and limitations.

## Component Diagram

![Component Diagram](public/component_diagram.png)

## Folder Structure

The project follows a clean, modular architecture designed for maintainability and scalability:

```text
├── .github
│   └── workflows
│       └── ci-cd.yml        # GitHub Actions workflow for testing, building and deploying the application
├── app
│   ├── llms                 # Factory implementations for LLMs (Groq, Gemini, Ollama)
│   ├── embedding_models     # Factory implementations for Embeddings (HuggingFace, Gemini)
│   ├── config               # Configuration settings and environment variable management
│   ├── loaders              # Strategies for data ingestion (PDF, Markdown, Web scraping)
│   ├── models               # Pydantic data models for request/response validation
│   ├── services             # Core business logic (RAG orchestration, Retrieval, Chunking, Ingestion, Rate Limiting)
│   └── main.py              # FastAPI entry point (API only)
├── evals                    # Offline RAG evaluation suite, golden set v4.0, and baselines
├── infra                    # Azure Container Apps Bicep template and deployment script
├── tests                    # Unit, integration, smoke, and E2E test suites
├── .streamlit
│   └── config.toml          # Streamlit theme configuration (dark/blue)
├── corpus                   # Source documents (PDF + Markdown) for the Knowledge Base
├── docs                     # Project documentation, evaluation guides, and phase reports
├── public                   # Static images and diagrams used in documentation
├── vector_store             # Persistent storage for FAISS vector indices
├── streamlit_app.py         # Streamlit frontend entry point
├── pytest.ini               # PyTest configuration (test paths, coverage, asyncio)
├── Dockerfile               # Production image definition (FastAPI API)
├── Dockerfile.ollama        # Custom image definition for Ollama pre-loaded with LLaMa2
├── docker-compose.yml       # Orchestration for local development
├── docker-compose.ci.yml    # Ephemeral Compose stack for CI HTTP E2E tests
├── requirements.txt         # Python dependencies for Streamlit UI
├── requirements-api.txt     # Python dependencies for FastAPI API
└── requirements-dev.txt     # Python dependencies for linting, testing, and coverage
```

**Detailed Breakdown**

- `app/llms` & `app/embedding_models`: Contains the **Factory** logic to instantiate the correct model provider based on user configuration or environment variables.
- `app/services`: Implements the **Service Layer**. `RetrieverService` owns the full retrieval pipeline with independent `dense` (FAISS MMR), `lexical` (cached Spanish BM25), and `hybrid` (RRF fusion) search modes configurable via `RETRIEVAL_MODE` or per-call `mode`, plus dense fallback and selective startup warm-up; `ChatService` delegates retrieval to `RetrieverService` and handles conversation history, context formatting, grounding prompts, source attribution, and LLM fallback generation; `ChunkingService` owns structure-aware splitting and deduplication; `DataIngestionService` manages corpus loading and atomic FAISS persistence; and `RateLimitService` owns the framework-agnostic sliding-window rate-limiting policy protecting `/api/chat` and `/rag/*`.
- `app/loaders`: Contains the logic to parse different data sources, normalizing them into a standard format for the vector store.
- `corpus`: Directory where raw documents (PDF and Markdown) are placed to be ingested by the system.
- `vector_store`: Versioned FAISS index; rebuilt locally when the corpus changes.

### Reindex corpus

The corpus combines local `corpus/*.pdf` and `corpus/*.md` files with the web sources in `app/config/config.py`. Rebuild the tracked FAISS index locally:

```powershell
.venv\Scripts\python.exe -m app.services.data_service
```

The command scrapes the configured URLs, embeds all sources and overwrites `vector_store/huggingface`. Commit the resulting index. CI and Docker copy the committed index; they do not scrape or rebuild it.

---

# Deployment

## API — Azure Container Apps (GHCR + OIDC)

- **Container image**: Built by GitHub Actions (`Dockerfile` `target: prod`, non-root `appuser`, pre-cached embeddings) and published to **GitHub Container Registry (GHCR)**.
- **Image name**: `ghcr.io/<owner>/chatbot-rag`
- **Tags**:
  - `latest`: points to the most recent successful build from `main`.
  - `sha-<7-chars>`: immutable commit SHA tag used for deployments and instant rollbacks.
- **CI/CD & Rollback flow**:
  - Pull Requests and pushes to `main` run **Semgrep SAST** (SARIF), **Ruff + Unit Tests**, **FAISS Integration & API Regression**, **LLM Provider Smoke**, and **Docker Compose CI + HTTP E2E**.
  - Merges to `main` publish to GHCR and deploy to **Azure Container Apps** via **OIDC (`azure/login@v2`)**, followed by an **HTTPS Smoke Test** (`/health`, `/`, `/api/chat` contract, CORS) and **automatic rollback** on failure.
  - Manual rollback/redeploy: trigger `workflow_dispatch` on `main` with `image_tag=sha-<7-chars>` to skip CI/build and roll out an existing GHCR tag directly.
- **Rate limiting & scaling**: The API is pinned to a single replica (`apiMaxReplicas = 1` in `infra/`) so in-memory sliding-window limits match configured limits exactly; scaling to multiple replicas would require shared state (such as Redis or an API gateway).

## UI — Streamlit Community Cloud

- **Entry point**: `streamlit_app.py` (uses root `requirements.txt` for fast cloud builds).
- **Live URL**: [https://chatbot-rag-ui.streamlit.app/](https://chatbot-rag-ui.streamlit.app/)
- **Deploy**: Connected directly to this GitHub repository. Deploys automatically on every push to `main`.
- **Environment variable**: `API_URL = "<azure-container-app-url>"` configured in Streamlit Cloud secrets.

---

# Deployment with Docker on Local Machines

## Prerequisites

- Ensure **Docker** and **Docker Compose** are installed on your machine.
- Verify you have sufficient memory (at least 8GB RAM recommended) if running the local **Ollama** instance.

## Steps to Deploy

- **Clone the Repository**: Clone the project repository to your local machine:

```sh
  git clone https://github.com/marianoInsa/ChatBot-RAG.git
  cd ChatBot-RAG
```

- **Start the Services**: Run the following command to start the containers using the provided `docker-compose.yml` file. This will pull the pre-loaded Ollama image and build the backend:

```sh
docker compose up
```

- **Access the Chatbot**: Once the containers are running, open the Streamlit UI at [http://localhost:8501](http://localhost:8501). You can also access the API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

## Test and Verify

Open a browser and navigate to the Streamlit UI at [http://localhost:8501](http://localhost:8501). Select a model, enter your API Key if needed, and start chatting. You can also access the FastAPI docs at [http://localhost:8000/docs](http://localhost:8000/docs).

Ask sample questions related to the loaded corpus (e.g., "Hermanos Jota" furniture, consumer rights, shipping, or postal services), such as:

1. _¿Qué productos ofrecen en Hermanos Jota? (What products do you offer at Hermanos Jota?)_

<table>
  <tr>
    <td align="center"><strong>Gemini</strong></td>
    <td align="center"><strong>Groq</strong></td>
  </tr>
  <tr>
    <td><img src="public/Q1-Gemini.png" width="450"></td>
    <td><img src="public/Q1-Groq.png" width="450"></td>
  </tr>
</table>

2. _¿De qué material están hechos sus productos? (What material are your products made of?)_

<table>
  <tr>
    <td align="center"><strong>Gemini</strong></td>
    <td align="center"><strong>Groq</strong></td>
  </tr>
  <tr>
    <td><img src="public/Q2-Gemini.png" width="450"></td>
    <td><img src="public/Q2-Groq.png" width="450"></td>
  </tr>
</table>

3. _¿Cuáles son sus productos disponibles? (What products are available?)_

<table>
  <tr>
    <td align="center"><strong>Gemini</strong></td>
    <td align="center"><strong>Groq</strong></td>
  </tr>
  <tr>
    <td><img src="public/Q3-Gemini.png" width="450"></td>
    <td><img src="public/Q3-Groq.png" width="450"></td>
  </tr>
</table>

4. _¿Hacen envíos a Chaco? (Do you ship to Chaco?)_ _(a province in Argentina)_

<table>
  <tr>
    <td align="center"><strong>Gemini</strong></td>
    <td align="center"><strong>Groq</strong></td>
  </tr>
  <tr>
    <td><img src="public/Q4-Gemini.png" width="450"></td>
    <td><img src="public/Q4-Groq.png" width="450"></td>
  </tr>
</table>

5. _¿Cómo puedo contactarlos y ubicarlos? (How can I contact you and find you?)_

<table>
  <tr>
    <td align="center"><strong>Gemini</strong></td>
    <td align="center"><strong>Groq</strong></td>
  </tr>
  <tr>
    <td><img src="public/Q5-Gemini.png" width="450"></td>
    <td><img src="public/Q5-Groq.png" width="450"></td>
  </tr>
</table>

**Shut Down the Services**: When you're done testing, stop and remove the containers using:

```sh
docker compose down
```

---

# Testing

## Strategy

The project uses **PyTest**, **pytest-cov**, **httpx**, and **Ruff** (`pip install -r requirements-dev.txt`) across 5 verification layers:

1. **Unit tests** (`tests/llms/`, `tests/embedding_models/`, `tests/loaders/`, `tests/services/`, `tests/evals/`, `tests/test_config.py`, `tests/test_main.py`, `tests/test_streamlit_ui.py`): isolated with mocks (`>= 80%` coverage gate).
2. **Integration & API Regression** (`tests/integration/`): loads the real FAISS index (`vector_store/huggingface`) and verifies HTTP contracts with a deterministic LLM.
3. **LLM Provider Smoke** (`tests/smoke/`): lightweight live connectivity check against Groq and Gemini APIs.
4. **Container E2E** (`tests/e2e/`): runs HTTP checks against the production container started via `docker-compose.ci.yml`.
5. **SAST**: **Semgrep** (`p/python`, `p/owasp-top-ten`, `p/secrets`, `p/dockerfile`) blocking `ERROR` findings and uploading SARIF to GitHub Code Scanning.

## CI/CD Integration

All checks run automatically in `.github/workflows/ci-cd.yml` on Pull Requests and pushes to `main`:

```text
semgrep + lint-and-unit + integration-regression + llm-provider-smoke → docker-compose e2e → publish-ghcr → deploy-azure (OIDC + smoke + auto-rollback)
```

## Running Tests Manually

```sh
# Install dev & test dependencies
pip install -r requirements-dev.txt

# Lint check
ruff check app evals tests streamlit_app.py

# Run unit tests with coverage gate
pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80

# Run integration & API regression tests (real FAISS)
pytest tests/integration -v
```

---

© 2026 | Made with blood, sweat, and tears by [Mariano Insaurralde](https://www.linkedin.com/in/marianoinsa).
