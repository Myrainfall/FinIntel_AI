PY ?= python
.PHONY: data train validate governance corpus finetune eval gate test test-fast run manifest all

data:        ## download SEC XBRL frames (public) and build the panel
	$(PY) -m finintel.quant.sec_data
corpus:      ## synthetic portfolio + documents + real 10-K excerpts
	$(PY) scripts/build_portfolio.py && $(PY) scripts/build_synthetic_corpus.py && $(PY) scripts/fetch_sec_filings.py
train:       ## baseline / benchmark / challenger models, MLflow tracked
	$(PY) -m finintel.quant.train
validate:    ## independent validation
	$(PY) -m finintel.validation.validate
governance:  ## rebuild inventory, workflow records, MDD / VR documents
	$(PY) -m finintel.governance.seed
finetune:    ## LoRA experiment (CPU, ~1h)
	$(PY) -m finintel.finetune.dataset && $(PY) -m finintel.finetune.lora train && $(PY) -m finintel.finetune.lora evaluate
eval:        ## retrieval comparison + end-to-end RAG evaluation
	$(PY) -m finintel.genai_eval.rag_eval retrieval && $(PY) -m finintel.genai_eval.rag_eval
gate:        ## release gates (non-zero exit on failure)
	$(PY) -m finintel.mlops.monitoring
manifest:    ## dataset / prompt versioning manifest
	$(PY) -m finintel.mlops.versioning
test-fast:
	$(PY) -m pytest -q -m "not slow"
test:
	$(PY) -m pytest -q
run:
	uvicorn finintel.api.main:app --reload --port 8000
