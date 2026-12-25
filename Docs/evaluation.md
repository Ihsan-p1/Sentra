# How Sentra was measured

This page explains the table in the [README](../README.md): what each number means and what it does not show. The full reports, with every interval, are in [`evaluation/results/`](../evaluation/results/).

"Model A" is the trained model at each stage and "Model B" is the simple rule it is compared with.

## The check for made-up claims is not shown better than keyword overlap

Model A is a logistic regression over five similarity and overlap features, trained on synthetic pairs. Three hand-written overrides and a similarity floor sit on top, because the synthetic weights were not trusted. Model B flags a sentence when its keyword overlap with the sources is under 0.3. I labelled 152 sentences from answers to 9 questions; 70 were not supported by the retrieved text.

| | Model A | Model B | Flag nothing | Flag everything |
|---|---|---|---|---|
| Recall | 54.3% | 47.1% | 0.0% | 100% |
| Precision | 59.4% | 57.9% | n/a | 46.1% |
| F1 | 56.7% [40.7, 71.2] | 52.0% [33.8, 69.0] | 0.0% | 63.1% |
| Macro F1 | 0.613 | 0.588 | 0.350 | 0.315 |

- Recall, precision and F1 are for the unsupported class, which is 46.1% of the sentences. That is why flagging everything beats both models on F1. Macro F1 averages both classes, and there both models beat both guesses.
- On the same sentences Model A leads Model B by 4.7 points of F1, with a 95% interval of -5.0 to +16.4 over questions (`python scripts/compare_checks.py`). The interval contains zero, so the reading is "not shown different", not "equal".
- In a separate check, the overrides and the floor changed none of the 152 decisions. The regression alone scores the same 56.7%.
- Refitting the regression on my own labels did not help: F1 43.4% [30.5, 54.0].
- Swapped facts mostly pass. Of 17 supported sentences with one fact changed, Model A flags 3 and Model B flags 5. Model A had flagged none of the 17 before the change, Model B 3 of its 5. Neither model compares years or numbers exactly: Model A finds none of the 8 changed years, Model B 1.

I labelled alone. Relabelling 30 sentences blind gave Cohen's kappa 0.93, which measures my consistency with myself. An AI assistant's reading was shown to me after each answer, and I then changed 8 labels, so later answers may lean towards it. Report: [`hallucination_real.md`](../evaluation/results/hallucination_real.md).

## Hybrid search gained 12.7 points on summaries, and the full-text rerun could not test it

Before running anything I set a rule for keeping a new search method over the dense search the app uses: at least 5 more points of Recall@5 (the share of relevant articles in the top 5), MRR@10 (how high the first relevant one ranks) down by at most 2 points, and p95 latency of at most 1000 ms. On article summaries, combining dense search with TF-IDF passed (+12.7 points [+3.1, +22.5]). A cross-encoder reranker gained more (+18.7 [+10.1, +28.1]) but took 1266 ms.

On full articles every system scored 39% to 40% against a ceiling of 48.8% (some questions have more than 5 relevant articles), and the hybrid gained +0.0 [-4.2, +3.5]. By the rule it is not kept, so the app still uses dense search. This does not show that the first gain was false: the corpus, questions, relevance labels and ceiling all changed together. Reports: [`retrieval.md`](../evaluation/results/retrieval.md), [`retrieval_fulltext.md`](../evaluation/results/retrieval_fulltext.md).

## Refusal catches most unrelated questions and mostly misses other countries' elections

Sentra refuses when the best match scores under a threshold, shown in brackets. The app's defaults are 0.35 and, in strict mode, 0.42, which gave the same 4 of 12 on summaries. The full-text thresholds were tuned for that corpus. These are held-out questions, and half of the unanswerable ones are about elections elsewhere:

| | Summaries (0.35) | Full text (0.48) | Full text, strict (0.55) |
|---|---|---|---|
| Answerable questions refused by mistake | 0 of 25 | 0 of 12 | 0 of 12 |
| Unanswerable questions refused | 4 of 12 | 7 of 12 | 9 of 12 |
| of which about elections elsewhere | 0 of 6 | 1 of 6 | 3 of 6 |

## My bias classifier catches 1 of the 19 loaded sentences I marked

I tested [`neutral`](https://github.com/Ihsan-p1/neutral) on 145 sentences from this corpus before connecting it. It is not shown to beat "all neutral" here, so Sentra does not call it. Report: [`deberta_sentra.md`](../evaluation/results/deberta_sentra.md).

## Two stages are not measured on real labels

- **Source attribution (the "Framing" model).** The README once quoted 79% accuracy. That split had the title and body of the same article on both sides of train and test, so I no longer quote it. A fair number needs a split by article, compared with the majority class (57.8%).
- **Confidence.** The Random Forest was only tested on synthetic data (88.89% in range, against 44.44%), and its baseline is a fixed rule that counts chunks and sources, which is a weak opponent.

## Two corpora, and the default one holds summaries

| | Summaries (default) | Full text |
|---|---|---|
| File | `data/election_articles.json` (tracked) | `data/raw/fulltext_corpus.json` (local only) |
| Articles | 154: Antara 89, Tempo 34, ABC 31 | 63 news: Antara 39, Tempo 24 |
| Median length | 97 words | 309 words |

The summaries are not the outlets' own words. I checked three against their source pages: none of 9 sentences appears verbatim, and two summaries carry details the source does not. "Supported" therefore means "stated in the retrieved text", not "true to the outlet".

The full-text corpus is not in git. The repository holds the URL list ([`data/fulltext/manifest.json`](../data/fulltext/manifest.json)) and the code that builds the corpus from saved pages. Tempo's `robots.txt` says `ai-train=no`, so no code here fetches Tempo and its full text trains no model. The default corpus has no such exclusion: the source attribution model does train on its 34 Tempo summaries.

## Other limits

- The corpus covers one event, the 2024 election and its aftermath, so differences between outlets are narrow.
- Every figure was measured with `qwen2.5:3b` running locally. Another generator would change the answers and the hallucination figures.
- `qwen2.5:3b` is under Qwen's research licence, so this setup cannot back commercial use.
