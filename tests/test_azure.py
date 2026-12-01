import json

import httpx

from finintel.azure.clients import SEARCH_API_VERSION, AzureSearchClient, KeyVaultSecrets
from finintel.llm.providers import AzureOpenAIProvider


def test_azure_openai_v1_request_shape():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"], seen["headers"], seen["body"] = str(req.url), req.headers, json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "INSUFFICIENT EVIDENCE"}}],
                                         "usage": {"prompt_tokens": 1000, "completion_tokens": 10}})

    p = AzureOpenAIProvider(endpoint="https://x.openai.azure.com", deployment="gpt-4o-mini", api_key="k",
                            transport=httpx.MockTransport(handler))
    r = p.chat([{"role": "user", "content": "hi"}])
    assert seen["url"] == "https://x.openai.azure.com/openai/v1/chat/completions"
    assert seen["body"]["model"] == "gpt-4o-mini" and seen["body"]["temperature"] == 0
    assert r["prompt_tokens"] == 1000 and r["cost_usd"] > 0


def test_entra_token_preferred_over_key():
    def handler(req):
        assert req.headers["Authorization"] == "Bearer tok" and "api-key" not in req.headers
        return httpx.Response(200, json={"value": "s3cret"})
    kv = KeyVaultSecrets("https://kv.vault.azure.net", token_provider=lambda: "tok", transport=httpx.MockTransport(handler))
    assert kv.get("x") == "s3cret"


def test_search_security_filter_and_hybrid_body():
    f = AzureSearchClient.security_filter(["analyst"], tickers=["AMC"])
    assert "analyst,all" in f and "is_latest eq true" in f and "AMC" in f
    assert "effective_date le 2025-01-01" in AzureSearchClient.security_filter(["x"], as_of="2025-01-01")
    seen = {}

    def handler(req):
        seen["q"], seen["body"] = str(req.url), json.loads(req.content)
        return httpx.Response(200, json={"value": [{"chunk_id": "c1"}]})
    c = AzureSearchClient("https://s.search.windows.net", api_key="k", transport=httpx.MockTransport(handler))
    out = c.hybrid_search("idx", "debt", [0.1] * 384, ["analyst"])
    assert out[0]["chunk_id"] == "c1" and f"api-version={SEARCH_API_VERSION}" in seen["q"]
    assert seen["body"]["vectorQueries"][0]["fields"] == "content_vector" and seen["body"]["queryType"] == "semantic"


def test_index_definition_has_acl_and_vector_fields():
    d = AzureSearchClient("https://s").index_definition("idx")
    names = {f["name"] for f in d["fields"]}
    assert {"allowed_roles", "content_vector", "effective_date", "is_latest"} <= names
