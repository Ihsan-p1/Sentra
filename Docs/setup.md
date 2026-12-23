# Setup, evaluations and tests

What the commands under "Run it" in the [README](../README.md) need, and how to reproduce the numbers. Run everything from the repository root.

## First run

- **The model needs the Modelfile step.** Ollama defaults to a 2048-token context window and cuts longer prompts without an error, which looks like a search bug. `ollama/Modelfile` sets `num_ctx 8192`.
- **`.env`:** set `DATABASE_URL`. A local Ollama needs no API key. For a hosted model, point `LLM_BASE_URL` at it and set `OPENROUTER_API_KEY` or `GROQ_API_KEY`.
- **Training is part of setup.** The trained files are not in git, so a fresh clone has to run both training scripts.
- **Before exposing the server,** set `INGEST_API_KEY`. Without it, anyone who can reach `POST /api/ingest` can add articles to the corpus. `CORS_ALLOW_ORIGINS` allows only localhost by default.

## Reproduce the evaluations

```bash
python scripts/evaluate_hallucination.py   # -> evaluation/results/hallucination_real.md
python scripts/evaluate_retrieval.py       # -> evaluation/results/retrieval.md, about 7 minutes
python scripts/evaluate_models.py          # -> evaluation_results/latest_evaluation.md (synthetic)
```

The hallucination evaluation loads the trained detector, so train first. The retrieval run needs the database and downloads a 471 MB reranker.

A clone cannot reproduce the full-text retrieval run or the bias-classifier measurement on its own, because they need outlet text and my label sheet. To rebuild the full-text corpus, save the 26 Tempo pages listed in the manifest (24 news, 2 opinion) from a browser as `data/raw/tempo/<id>.html`. The id is the number after `/read/` in the page's canonical link. Then:

```bash
python scripts/fulltext/fetch_antara.py    # the 39 Antara pages -> data/raw/antaranews/
python scripts/fulltext/build_corpus.py    # -> data/raw/fulltext_corpus.json
# in .env set CORPUS_PATH=data/raw/fulltext_corpus.json, RETRIEVAL_THRESHOLD=0.48
# and RETRIEVAL_THRESHOLD_STRICT=0.55, then:
python scripts/tools/refresh_database.py
python scripts/evaluate_retrieval.py --questions evaluation/datasets/fulltext_questions.json --gold evaluation/datasets/retrieval_gold_fulltext.json --out-name retrieval_fulltext --gold-check evaluation/datasets/retrieval_gold_fulltext_check.json   # about 28 minutes on CPU
```

Run `refresh_database.py` after any change to `CORPUS_PATH` or the embedding model. It embeds every chunk again and verifies what it wrote.

## Tests

```bash
pytest                    # 621 pass, 24 skipped: no server, database or model weights needed
pytest -m integration     # the 24: 14 need PostgreSQL, 10 need a running server
python scripts/uat.py     # user acceptance test against a live server with Ollama
```

> Warning: `tests/test_schema_integration.py` empties the article tables. It refuses to run
> unless the database name contains `test`, `_ci`, `ci_` or `scratch`. Point it at a
> disposable database with `SENTRA_TEST_DATABASE_URL`.

The committed acceptance run, from 2026-07-26, passed 31 of 31 checks ([report](../evaluation_results/uat_report.json)). It does not include five checks that are now in the script (36 in total), or later changes to the pipeline.
