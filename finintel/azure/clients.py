"""Azure integration clients (Module H) — CONFIGURED INTEGRATION, NOT VERIFIED LIVE.

No Azure subscription was authorised for this project, so these clients are exercised only
against mocked HTTP transports in tests/test_azure.py. Each client mirrors the local component
it would replace:

  local component                      Azure service                      client
  -----------------------------------  ---------------------------------  ---------------------
  rag/index.py HybridIndex             Azure AI Search (hybrid + vector)  AzureSearchClient
  rag/documents.py pypdf/docx parsers  Azure AI Document Intelligence     DocumentIntelligenceClient
  data/ folder                         Azure Blob Storage                 BlobClient
  .env / environment variables         Azure Key Vault                    KeyVaultSecrets
  llm/providers.py LocalHFProvider     Azure OpenAI (v1 API)              llm.providers.AzureOpenAIProvider
  audit.jsonl + request metrics        Application Insights (OpenTelemetry) configure_telemetry()

Authentication: Microsoft Entra ID via managed identity (azure-identity DefaultAzureCredential)
is the intended mode; keys are supported for local testing only. API versions were checked
against Microsoft Learn on 2026-12-01 (AI Search data plane stable 2026-04-01).
"""
from __future__ import annotations

import os
from typing import Callable

import httpx

SEARCH_API_VERSION = "2026-04-01"
DOCINTEL_API_VERSION = "2024-11-30"
KEYVAULT_API_VERSION = "7.5"
BLOB_API_VERSION = "2025-01-05"


def entra_token_provider(scope: str) -> Callable[[], str]:
    """Managed-identity / developer credential token provider (requires azure-identity)."""
    from azure.identity import DefaultAzureCredential  # optional dependency
    cred = DefaultAzureCredential()
    return lambda: cred.get_token(scope).token


class _Base:
    def __init__(self, endpoint: str, api_key: str | None = None, token_provider: Callable[[], str] | None = None,
                 transport: httpx.BaseTransport | None = None, key_header: str = "api-key"):
        self.endpoint = endpoint.rstrip("/")
        self.api_key, self.token_provider, self.transport, self.key_header = api_key, token_provider, transport, key_header

    def _headers(self) -> dict:
        if self.token_provider:
            return {"Authorization": f"Bearer {self.token_provider()}"}
        if self.api_key:
            return {self.key_header: self.api_key}
        raise RuntimeError("no credentials configured")

    def _client(self) -> httpx.Client:
        return httpx.Client(transport=self.transport, timeout=60)


class AzureSearchClient(_Base):
    """Index schema mirrors the local chunk store, including security-trimming fields."""

    def index_definition(self, name: str, dims: int = 384) -> dict:
        return {
            "name": name,
            "fields": [
                {"name": "chunk_id", "type": "Edm.String", "key": True, "filterable": True},
                {"name": "content", "type": "Edm.String", "searchable": True, "analyzer": "en.microsoft"},
                {"name": "title", "type": "Edm.String", "searchable": True},
                {"name": "doc_id", "type": "Edm.String", "filterable": True},
                {"name": "version", "type": "Edm.Int32", "filterable": True},
                {"name": "is_latest", "type": "Edm.Boolean", "filterable": True},
                {"name": "effective_date", "type": "Edm.DateTimeOffset", "filterable": True, "sortable": True},
                {"name": "doc_type", "type": "Edm.String", "filterable": True, "facetable": True},
                {"name": "ticker", "type": "Edm.String", "filterable": True},
                {"name": "locator", "type": "Edm.String"},
                {"name": "allowed_roles", "type": "Collection(Edm.String)", "filterable": True},
                {"name": "content_vector", "type": "Collection(Edm.Single)", "searchable": True,
                 "dimensions": dims, "vectorSearchProfile": "hnsw-profile"},
            ],
            "vectorSearch": {"algorithms": [{"name": "hnsw", "kind": "hnsw"}],
                             "profiles": [{"name": "hnsw-profile", "algorithm": "hnsw"}]},
            "semantic": {"configurations": [{"name": "default", "prioritizedFields": {
                "titleField": {"fieldName": "title"}, "prioritizedContentFields": [{"fieldName": "content"}]}}]},
        }

    def create_index(self, name: str, dims: int = 384) -> dict:
        with self._client() as c:
            r = c.put(f"{self.endpoint}/indexes/{name}", params={"api-version": SEARCH_API_VERSION},
                      headers=self._headers(), json=self.index_definition(name, dims))
        r.raise_for_status()
        return r.json()

    def upload(self, name: str, docs: list[dict]) -> dict:
        with self._client() as c:
            r = c.post(f"{self.endpoint}/indexes/{name}/docs/index", params={"api-version": SEARCH_API_VERSION},
                       headers=self._headers(), json={"value": [{"@search.action": "mergeOrUpload", **d} for d in docs]})
        r.raise_for_status()
        return r.json()

    @staticmethod
    def security_filter(roles: list[str], as_of: str | None = None, tickers: list[str] | None = None) -> str:
        """OData filter implementing the same pre-retrieval ACL/date/version rules as the local index."""
        safe = [r.replace("'", "''") for r in roles] + ["all"]
        parts = ["allowed_roles/any(r: search.in(r, '" + ",".join(safe) + "', ','))"]
        if as_of:
            parts.append(f"effective_date le {as_of}T23:59:59Z")
        else:
            parts.append("is_latest eq true")
        if tickers:
            parts.append("search.in(ticker, '" + ",".join(t.replace("'", "''") for t in tickers) + "', ',')")
        return " and ".join(parts)

    def hybrid_search(self, name: str, query: str, vector: list[float], roles: list[str], k: int = 6,
                      as_of: str | None = None, tickers: list[str] | None = None, semantic: bool = True) -> list[dict]:
        body = {"search": query, "top": k, "filter": self.security_filter(roles, as_of, tickers),
                "vectorQueries": [{"kind": "vector", "vector": vector, "fields": "content_vector", "k": 50}],
                "select": "chunk_id,doc_id,version,title,locator,content,effective_date"}
        if semantic:
            body.update({"queryType": "semantic", "semanticConfiguration": "default"})
        with self._client() as c:
            r = c.post(f"{self.endpoint}/indexes/{name}/docs/search", params={"api-version": SEARCH_API_VERSION},
                       headers=self._headers(), json=body)
        r.raise_for_status()
        return r.json().get("value", [])


class DocumentIntelligenceClient(_Base):
    def analyze_layout(self, pdf_bytes: bytes) -> str:
        """Starts prebuilt-layout analysis; returns the Operation-Location URL to poll."""
        with self._client() as c:
            r = c.post(f"{self.endpoint}/documentintelligence/documentModels/prebuilt-layout:analyze",
                       params={"api-version": DOCINTEL_API_VERSION}, headers={**self._headers(), "Content-Type": "application/pdf"},
                       content=pdf_bytes)
        r.raise_for_status()
        return r.headers["Operation-Location"]


class BlobClient(_Base):
    def put(self, container: str, blob: str, data: bytes) -> int:
        with self._client() as c:
            r = c.put(f"{self.endpoint}/{container}/{blob}", content=data,
                      headers={**self._headers(), "x-ms-blob-type": "BlockBlob", "x-ms-version": BLOB_API_VERSION})
        r.raise_for_status()
        return r.status_code


class KeyVaultSecrets(_Base):
    def get(self, name: str) -> str:
        with self._client() as c:
            r = c.get(f"{self.endpoint}/secrets/{name}", params={"api-version": KEYVAULT_API_VERSION}, headers=self._headers())
        r.raise_for_status()
        return r.json()["value"]


def configure_telemetry() -> bool:
    """Send traces/metrics/logs to Application Insights when a connection string is present."""
    conn = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if not conn:
        return False
    from azure.monitor.opentelemetry import configure_azure_monitor  # optional dependency
    configure_azure_monitor(connection_string=conn)
    return True
