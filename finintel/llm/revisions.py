"""Pinned Hugging Face model revisions (supply-chain control; bandit B615).

Loading a model by name alone fetches whatever `main` points to today, so an upstream push could silently
change behaviour after validation. Every load site passes `revision=REV[name]`. Changing a revision is a
model change: re-run the evaluations and record it in the inventory (GA-002, GA-003, GA-004 / GA-001).
"""
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
BGE = "BAAI/bge-small-en-v1.5"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REV = {
    QWEN: "7ae557604adf67be50417f59c2c2f167def9a775",
    BGE: "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    RERANKER: "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}
