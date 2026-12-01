# Start here: what FinIntel AI is, in plain English

## The one-sentence version
FinIntel AI is a working demo of the internal software an investment firm's credit team would use: it helps
analysts find evidence in documents, helps a portfolio manager see risk in a bond portfolio, automates routine
operations checks, and keeps every AI model under the kind of controls a regulated bank or asset manager needs.

It is a **personal portfolio project**. The firm ("Harborview"), its fund, positions and internal documents are
made up; the company financials and 10-K excerpts are real public SEC data.

## The story it tells (use this in an interview)
A portfolio manager runs a $157m corporate-bond fund. Every week they must answer: *which companies we lend to are
getting worse, how much could we lose, and what do we tell the investment committee?* Doing that by hand means
reading filings, building spreadsheets and writing a memo - a day's work. FinIntel does it in about 20 seconds:

1. **Flags deteriorating issuers** using a machine-learning model trained on real SEC data plus simple policy
   rules (bond price, rating, analyst outlook). Result: 4 companies need review.
2. **Finds the evidence**: an AI search engine reads filings and research and answers questions *with citations*,
   and only from documents that user is allowed to see.
3. **Measures the damage**: bond maths shows what a downgrade or a default would cost the fund.
4. **Drafts the memo** for the investment committee: every sentence either cites a document or comes from a calculation.
5. **Checks the models it used**: which ones are approved and which are still being validated. A human makes the decision.

## The pieces, and what each proves you can do
| Piece | What it is | The skill it shows |
|---|---|---|
| Research Copilot (RAG) | Search + AI answers over documents, with citations, access control and "I don't know" when unsure | Generative AI, retrieval, information security |
| Distress model | XGBoost model on 73,785 real company-years predicting financial distress | Quantitative modelling, Python, data engineering |
| Model validation (SR 26-2) | An independent-style review of that model: tests, findings, approval with restrictions | Model risk management, regulatory awareness |
| Fine-tuning lab | Trained a small open LLM to extract risks from text; measured it honestly; it was **not** good enough to adopt | LLM fine-tuning, evaluation, judgement |
| Portfolio & compliance | Exposures, limits, stress tests, pre-trade checks | Finance knowledge, deterministic risk calculations |
| Operations | Settlement exceptions, document routing, policy checks, automatic reports | Business process automation, measuring value |
| Governance & MLOps | Model inventory, release gates, audit log, drift monitoring | Production discipline, controls |

## How to see it yourself
**Screenshots** (no installation): `docs/screenshots/` - start with `1_pm_scenario.png`.

**Run it on your own computer** (Windows, Mac or Linux; needs Python 3.13 and git; first start downloads
about 200 MB of AI models and builds the search index, so allow a few minutes):
```bash
git clone https://github.com/Myrainfall/FinIntel_AI.git
cd FinIntel_AI
git checkout claude/admiring-noether-z9vcce
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m uvicorn finintel.api.main:app --port 8000
```
Open http://localhost:8000, pick the user **pat.pm** (top right), click **PM Scenario**, then **Run scenario**.
Then try **Research Copilot**; switch the user to **ana.analyst** and notice confidential documents disappear.
(The fine-tuned extractor's weights are not in git, so that one feature shows "unavailable"; everything else works.)

## What to say when asked "what did you build?" (about 60 seconds)
"I built an end-to-end AI platform for a fictional institutional credit manager to practise the problems a real
one faces. It combines a retrieval-augmented research assistant that cites its sources and respects document
permissions, a distress-prediction model trained on real SEC data, and a portfolio and compliance engine. The
part I'm proudest of is the discipline around it: every model is in an inventory, validated against pre-declared
thresholds, and the app shows its validation status at the moment someone relies on it. I also report what
didn't work - for example, I fine-tuned a small LLM for risk extraction, it beat prompting by a wide margin but
still hallucinated on real filings, so by my own pre-declared rule I didn't adopt it."

## What NOT to say
- Not "production" and not work done for an employer: it is a personal project on public and synthetic data.
- Not "it saves 142 hours a month" as a fact: that figure rests on hypothetical manual-time assumptions.
- Not that scores are probabilities of default: they are relative rankings.

## Where to go next
- 5-minute demo: `docs/DEMO_PM_SCENARIO.md` · Architecture: `docs/ARCHITECTURE.md`
- Interview questions: `docs/INTERVIEW_*.md` (and the interview question bank in `interview/`)
