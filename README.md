# AI & academic integrity on Hacker News — discourse study

Pipeline (run from this folder, Python 3 + scikit-learn + vaderSentiment):

1. `scripts/01_collect_stories.py`: 39 HN Algolia searches, stories since 2022-12-01 with ≥5 comments → `data/stories_raw.json`
2. (inline filter) AI-term + education-term title filter → `data/stories_filtered.json`
3. `scripts/02_curate_and_fetch.py`: hand-curated exclusions; full comment trees → `data/stories.json`, `data/comments_raw.json`
4. `scripts/04_topics.py`: TF-IDF + NMF (k=22) → `data/W.npy`, `data/topic_model.json` (03 = model-selection exploration)
5. `scripts/05_analyze.py`: topics → 13 themes, VADER sentiment, 18 argument-frame cue patterns → `data/comments_scored.json`
6. `scripts/06_build_data.py`: curated argument map (quotes verified verbatim) + aggregates → `data/dashboard_data.json`

Dashboard: `site/index.html` (D3 v7) loads `site/data.json` (a copy of `data/dashboard_data.json`).
Serve locally with `python3 -m http.server` in `site/`.

## Data not in this repository

`data/comments_raw.json` and `data/comments_scored.json` (≈10 MB, include HN usernames) are left out.
Recreate them with `python3 scripts/02_curate_and_fetch.py` then `python3 scripts/04_topics.py && python3 scripts/05_analyze.py`.
Re-fetching may return slightly different comments if any were edited or deleted on HN since 2026-12-07.
The dashboard data (`site/data.json`) is included and holds comment excerpts without usernames.
