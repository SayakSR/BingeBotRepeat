# TMDB reference database (`tmdb.sqlite`)

`drivers/extraction.py` indexes **titles, years, production companies, and countries** from two SQLite tables, `movies` and `tv_shows`, baked into **`tmdb.sqlite`** in **this folder**. The release bundle does **not** ship TMDB-owned data—you build the file locally under [TMDB’s API terms](https://www.themoviedb.org/documentation/api/terms-of-use).

## Official API docs

Register for an API key and review v3 endpoints in the **[TMDB Getting Started guide](https://developer.themoviedb.org/docs/getting-started)**. The script here uses HTTPS JSON only (stdlib `urllib`).

## Recommended: `build_tmdb_from_api.py`

Builds **`tmdb.sqlite`** by calling TMDB:

1. **Discover** — paginated `/discover/movie` and `/discover/tv` to gather candidate IDs (`sort_by`, `vote_count.gte`, and `page`; defaults favor well-voted titles).
2. **Details** — for each ID, `/movie/{id}` or `/tv/{id}` so rows include genres, spoken languages, companies, overview, budgets (movies), episode counts (TV), etc.

Output schema matches **`build_tmdb.py`** (offline merge tool) so `extraction.py` and reporting code behave the same.

### Authentication

Prefer an environment variable (avoid committing secrets):

```bash
export TMDB_API_KEY="your_v3_read_access_token_or_key"
cd common/content_reference_list
python3 build_tmdb_from_api.py
```

Or pass once on the CLI:

```bash
python3 build_tmdb_from_api.py --api-key "…"
```

### Useful flags

| Flag | Meaning |
|------|---------|
| `--out PATH` | Default: `./tmdb.sqlite` in this directory. |
| `--max-movie-pages N` | Discover pages for movies (~20 titles each). Default `200`. |
| `--max-tv-pages N` | Discover pages for TV. Default `200`. |
| `--movie-sort` / `--tv-sort` | TMDB `sort_by` strings (defaults: `vote_count.desc`). |
| `--min-votes` | Raise to reduce obscure titles (`vote_count.gte`). Default `40`. |
| `--sleep SEC` | Pause between HTTP calls to stay polite vs. [rate limits](https://developer.themoviedb.org/docs/getting-started); backs off on HTTP 429 with `Retry-After`. |

A full crawl is thousands of HTTPS calls (`pages × detail`). Start with small `--max-*-pages` smoke tests before long runs.

### Attribution

TMDB asks you to attribute their service when using API data—for example:

> This product uses the TMDB API but is not endorsed or certified by TMDB.

## Offline alternative: `build_tmdb.py`

If you maintain **your own** tabular SQLite exports (`movies.db` / `tv_shows.db`) that you compiled under an appropriate licence (not redistribution of TMDB bulk dumps bundled with releases), merge them:

```bash
python3 build_tmdb.py --movies movies.db --tv-shows tv_shows.db --out tmdb.sqlite
```

Sources must expose a **`data`** table matching the extractor’s downstream layout (see script header).
