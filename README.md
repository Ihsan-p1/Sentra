# Sentra

![tests](https://github.com/Ihsan-p1/Sentra/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10-blue)
![status](https://img.shields.io/badge/status-prototype-orange)

Sentra is a chatbot that answers questions about the 2024 Indonesian election and shows how different outlets reported the same event. It searches a set of news articles first and writes its answer from what it finds (RAG). It runs on a laptop with a local 3B language model and answers in Indonesian or English.

It also checks its own answers for made-up claims, and I tested whether that check works on 152 sentences I labelled by hand. **The check I trained is not clearly better than a simple rule:** it scores 56.7% (F1), keyword matching scores 52.0%, and flagging every sentence would score 63.1%.

![Sentra answering "Who won the 2024 presidential election?", with the scores of Model A and Model B beside the answer](img/screenshot.png)

*A run on the full-text corpus. The panel on the right counts the sentences each check could not find in the articles: 8 of 14 for the trained check (Model A), 6 of 10 for the simple rule (Model B).*

```mermaid
flowchart LR
    Q[User query] --> L{Small talk?}
    L -->|greeting| SMALL[Direct reply<br/>no retrieval]
    L -->|question| R[Retrieval<br/>MiniLM + cosine]
    R -->|best chunk below threshold| REF[Refuse to answer]
    R --> G[Generation<br/>qwen2.5:3b via Ollama]
    R --> F[Framing<br/>DistilBERT / TF-IDF]
    G --> H[Hallucination check<br/>LogReg / keyword overlap]
    H --> C[Confidence<br/>RandomForest / heuristic]
    F --> OUT[Answer + A/B panel]
    C --> OUT
```

## Better search helped on article summaries, and nothing else clearly beat its baseline

| Measured | Result | Baseline | Data |
|---|---|---|---|
| Check for made-up claims | F1 56.7% [40.7, 71.2] | Keyword overlap 52.0%; flag everything 63.1% | 152 sentences I labelled |
| Hybrid search, article summaries | Recall@5 68.3% | Dense search 55.6% | 49 questions |
| Hybrid search, full articles | Recall@5 39.4% | Dense search 39.4% (ceiling 48.8%) | 12 questions |
| Refusing questions the articles cannot answer | 4 of 12 refused | None | 12 held-out questions |
| [`neutral`](https://github.com/Ihsan-p1/neutral), my bias classifier, on this news | Macro F1 0.5167 [0.4545, 0.6359] | "All neutral" 0.4649 | 145 sentences I labelled |

Recall@5 is the share of a question's relevant articles found in the top 5. The sets are small and one person made every label. [Docs/evaluation.md](Docs/evaluation.md) has the intervals, the method and the limits.

## Run it

You need Python 3.10, PostgreSQL, [Ollama](https://ollama.com) and a few GB of free disk.

```bash
createdb Sentra1
python -m venv venv
.\venv\Scripts\activate                    # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama create sentra-qwen:3b -f ollama/Modelfile
cp .env.example .env                       # then put your database password in DATABASE_URL
python scripts/tools/refresh_database.py   # ingest the corpus
python scripts/train_models.py             # hallucination detector + confidence scorer
python scripts/train_framing_bert.py       # DistilBERT source attribution
python -m uvicorn api.main:app --reload    # http://localhost:8000
```

`pytest` runs 621 tests without a server, database or model weights. [Docs/setup.md](Docs/setup.md) explains each step and how to reproduce the evaluations.

## Read more

- [Docs/evaluation.md](Docs/evaluation.md): what I measured, how, and what is still unmeasured.
- [Docs/setup.md](Docs/setup.md): setup, tests, and rebuilding the full-text corpus.

## Team

Sentra started as a three-person coursework project. Jjvers did the UI/UX, the conversation memory and some of the articles. nnnsrn did the dataset and the scraping. The evaluation work is mine. Licence: MIT.
