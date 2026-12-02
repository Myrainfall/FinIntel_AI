# Interview question bank schema (interview/bank/*.yaml)

Each file:
```yaml
topic: rag                      # short slug, same as file name
title: Retrieval-augmented generation
questions:
  - id: rag-01                  # <topic>-NN, unique
    level: 2                    # 1 basic, 2 intermediate, 3 advanced, 4 expert
    kind: reasoning             # reasoning | design | math | scenario | system_design | challenge
    question: "Why did you choose hybrid retrieval instead of dense-only?"
    answer: |                   # model answer, 80-250 words, first person where it is about this project
      ...
    rubric:                     # 3-6 points a strong answer must contain; used by the simulator's grader
      - point: "BM25 catches exact identifiers (tickers, section numbers) that embeddings blur"
        keywords: ["bm25", "exact", "keyword", "lexical", "identifier"]   # lowercase substrings; any one counts
    follow_up: "A harder question that probes the most likely gap in an answer to this one."
    evidence: ["docs/RAG_EXPERIMENT_REPORT.md"]   # repo files that support the answer's facts
```
Rules: every number in an answer must come from a file listed in `evidence`; no invented results; FinIntel is a
personal portfolio project on public and synthetic data, never described as production or employment work.
