# Interview preparation

How to use: answer aloud in under 2 minutes, then check the referenced module. Each answer should contain one
formula or mechanism, one number from this project, and one trade-off.

## Positioning (your story in 60 seconds)
"Nine years building and governing credit risk models at a large bank — consumer PD/LGD/EAD, PPNR and CECL/CCAR,
then wholesale PD for funds, asset managers, NBFIs and corporates. I've extended that into applied AI: I built an
integrated platform that combines a distress model on public SEC data, hybrid RAG over research and policy
documents with access control and citations, a LoRA fine-tuning experiment, and a governance layer that applies
SR 26-2 principles to the quantitative models while governing generative AI separately. Everything is evaluated
against pre-declared criteria, including where it fell short."
(Keep any employment history and this independent project strictly separate; the project is independent work.)

Deep-dive banks: [55 quantitative / validation / SR 26-2 questions](INTERVIEW_QUANT_MRM.md) and the RAG questions in [module 09](learning/09_retrieval_mathematics.md).

## Beginner bank (definitions with substance)
1. AUC vs PR-AUC — when does each mislead? (01)
2. What is BM25 and why does it beat embeddings on "T+1"? (02)
3. What is an embedding and cosine similarity? (02)
4. What is Reciprocal Rank Fusion? Write the formula. (02)
5. What is a cross-encoder and why is it slower than a bi-encoder? (02)
6. Define PSI and its thresholds. (07)
7. What is LoRA's rank and what does it control? (05)
8. Modified duration vs DV01. (04)
9. What is SR 26-2 and what did it supersede? (03)
10. What is prompt injection, direct vs indirect? (02, 06)

## Intermediate bank (trade-offs)
1. Pre-filter vs post-filter access control in retrieval. (02, TD-08)
2. Platt vs isotonic calibration — which did you choose and why? (01, TD-05)
3. Class weights vs SMOTE for a 5% event rate. (01)
4. Extractive vs generative answering in a regulated workflow. (02, TD-10)
5. How do you pick K and the abstention threshold, and how do you avoid tuning them on the test set? (02, 06)
6. Why time-based splits; what is out-of-time testing? (01)
7. Is a deterministic rules engine a model under SR 26-2? (03)
8. How do you version prompts and embeddings? (07)
9. Prompt engineering vs fine-tuning — when is each worth it? (05)
10. How would you take this from a single machine to production — identity, secrets, logging, rollback? (07)

## Advanced bank (failure analysis from this repo)
1. Your OOT calibration ratio is 1.94×. Diagnose and remediate; what use restrictions apply meanwhile? (03)
2. Your first injection defence failed. What happened and what is the structural fix? (TD-09)
3. Your retrieval evaluation reported nDCG > 1. What was wrong? (06)
4. A classifier with 90% accuracy and macro-F1 0.28 — explain to a business sponsor. (08)
5. A 6% par bond showed a 6.41% yield. How would you find that bug? (04)
6. An LLM judge says 95% of answers are grounded. How do you know the judge is right? (06)
7. The challenger beat the champion by 0.001 PR-AUC. Promote? (01, TD-06)
8. How do you validate a third-party embedding model under SR 26-2 §VII-style principles even though GenAI is out of scope? (03)
9. Labels arrive one year late. What do you monitor in between? (07)
10. A training job was killed mid-run by an infrastructure restart. What controls make this survivable? (07)

## Questions to ask the interviewer
- How does the firm currently separate MRM for traditional models from AI governance for GenAI tools?
- Where do RAG systems sit today: pilot, production, or blocked by evaluation/access-control concerns?
- What document estates matter most (research, IC memos, operational procedures), and how are entitlements modelled?
- Which cloud and model platform do the AI teams use, and how are model and prompt changes promoted?

## Evidence-based resume bullet suggestions
Not written to any resume (per instructions). Suggestions are listed in `docs/PROJECT_STATUS.md` → "Verified
achievements" once every referenced result is verified by an artifact in this repository.
