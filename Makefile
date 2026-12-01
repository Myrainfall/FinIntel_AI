PY ?= python
.PHONY: data train validate governance corpus finetune finetune-v2 am demo eval gate test test-fast run manifest all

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
finetune-v2: ## v2 risk extractor: data, LoRA + QLoRA training, five-way evaluation (CPU, ~5 h)
	$(PY) scripts/build_real_extraction_set.py && $(PY) -m finintel.finetune.data_v2 && \
	HF_HUB_OFFLINE=1 $(PY) -m finintel.finetune.train_v2 --method lora && \
	HF_HUB_OFFLINE=1 $(PY) -m finintel.finetune.train_v2 --method qlora && \
	HF_HUB_OFFLINE=1 $(PY) -m finintel.finetune.eval_v2 all
am:          ## asset-management data, business case (runs and times every workflow)
	$(PY) scripts/build_am_data.py && HF_HUB_OFFLINE=1 $(PY) -m finintel.am.business_case
demo:        ## portfolio-manager scenario (writes artifacts/am/demo/)
	HF_HUB_OFFLINE=1 $(PY) -m finintel.am.demo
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
