# AGENTS.md — rules for any AI agent working in this repository

## Non-negotiable rules
1. **Public or synthetic data only.** Never add confidential information from any current, former or prospective employer.
   Synthetic documents must carry the SYNTHETIC banner and `synthetic: true` metadata.
2. **Never fabricate results.** Every number in docs must come from an artifact produced by code in this repo
   (`artifacts/**`, `docs/models/*` are generated). If a run fails or a target is missed, report it.
3. **Do not tune test sets to hit targets.** Ground truth (`data/eval/rag_ground_truth.yaml`) and thresholds
   (`config/release_gates.yaml`) change only with a documented reason in `docs/TECHNICAL_DECISIONS.md`.
4. **Local-only scope.** The owner dropped Azure on 2026-12-01 (no Azure account). Do not add cloud
   integrations or claim any deployment; everything runs locally (optionally in the Docker image).
5. **No billable cloud resources** without the owner's explicit authorisation. No secrets in git.
6. **Financial calculations are deterministic Python.** LLMs retrieve, quote and explain; they never compute.
7. **SR 26-2** is the active MRM reference (SR 11-7 is superseded). Generative/agentic AI is outside SR 26-2
   (footnote 3) and is governed by the AI governance framework. Do not claim SR 26-2 applies to every asset manager.
8. **Do not modify the owner's resume.** Resume bullet *suggestions* go in `docs/INTERVIEW_PREPARATION.md` only,
   and only for verified functionality.
9. **Teach while building:** after each milestone add/update a `docs/learning/NN_*.md` module (12-part structure).
10. **Single integrated app:** new features plug into `finintel/api/main.py` and the existing UI sections.

## Workflow
- Inspect before modifying; run `make test-fast` (seconds) and `make test` (loads models) before committing.
- Regenerate evidence in order when inputs change: `make data → train → validate → governance → eval → gate`.
- Keep `docs/PROJECT_STATUS.md` and `docs/EVALUATION_RESULTS.md` in sync with artifacts.
- Commit completed, tested milestones; small commits; never force-push.
