# Ranking-method experiments (early-2010s pop playlist)

Offline experiments comparing the app's current ranking against nearest-neighbour,
cosine, k-means, Gaussian-mixture and learned-weight rankings. The live app (`app/`,
`static/`) is not modified by anything here; the experiments import `app/recommender.py`
and `app/language_filter.py` read-only so "current implementation" means the exact code
the app runs.

Full write-up: [`../approach_testing.pdf`](../approach_testing.pdf).

## Setup

```bash
cd "/path/to/music recommendation engine"
source venv/bin/activate
pip install -r experiments/requirements.txt   # keeps numpy < 2 (fastText breaks on numpy 2)
```

## Reproduce (in order)

```bash
python -m experiments.fetch_playlist      # 1. Apple Music playlist -> data/early_2010s_pop.csv
python -m experiments.match_reccobeats    # 2. ReccoBeats matches + audio features -> data/reccobeats_matches.csv, data/playlist_features.csv
python -m experiments.build_pools         # 3. seed-1261 splits + one candidate pool per split -> experiments/splits.json, experiments/pools/
python -m experiments.enrich_musicbrainz  # 4. release year + genre tags -> data/musicbrainz_era_genre.json (~1 req/s, slow when cold)
python -m experiments.run_experiments     # 5. all methods, dev selection, test, live, diagnostics -> experiments/results/
python -m experiments.make_report         # 6. approach_testing.pdf
```

Steps 5-6 need no network access: they read only the committed files in `data/`,
`experiments/splits.json` and `experiments/pools/`, so anyone can re-run the ranking
comparison exactly.

Steps 1-4 call external services. Every response is cached under
`experiments/cache/http/` (git-ignored), so re-running them on the same machine makes no
new calls. **ReccoBeats' recommendation endpoint is not deterministic** (two identical
requests share only ~20% of results), so a fresh run of step 3 without that cache would
draw different candidate pools. The committed `experiments/pools/` files are the
canonical record of the pools used in the report.

## Files

| Path | What it is |
|---|---|
| `data/early_2010s_pop.csv` | all 198 playlist entries: position, title, artist, album, Apple track id/URL, duration |
| `data/reccobeats_matches.csv` | per unique Apple track: match status, ReccoBeats id, ISRC, version class, notes, dataset role |
| `data/playlist_features.csv` | audio features of the 164 songs in the evaluation dataset |
| `data/musicbrainz_era_genre.json` | release year + genre tags by ISRC |
| `data/raw/` | raw playlist snapshot and full matching audit (every search candidate considered) |
| `experiments/splits.json` | exact dev/test split and dev folds (seed 1261) |
| `experiments/pools/<split>_candidates.json` | candidate features only (shuffled; ids never reveal labels) |
| `experiments/pools/<split>_labels.json` | relevance labels, kept separate from candidates |
| `experiments/pools/<split>_retrieval.json` | ReccoBeats calls, API ranks, held-out coverage |
| `experiments/results/` | `dev_grid.csv` (every setting x fold), `dev_summary.csv`, `selected_configs.json`, `test_fixed_pool.csv`, `live_pool_results.csv`, `retrieval_coverage.csv`, `top_recommendations_test.csv`, `summary.json` |
