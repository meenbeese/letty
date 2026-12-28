# Hosted deployment

Letty's Next.js frontend can deploy to Netlify. Run the FastAPI service on a separate Python host
with persistent disk storage; the frontend calls that API directly.

## Deploy the frontend

Create a site from this repository. The root `netlify.toml` sets `frontend` as the base directory,
uses `bun run build`, and pins Bun to 1.4.4. Set `NEXT_PUBLIC_API_BASE_URL` in the Netlify build
environment to the public FastAPI URL. Netlify handles the Next.js frontend; keep the Python API
on a separate host with a persistent disk.

## Deploy the API

Use `backend/Dockerfile` as the API service image. Attach a persistent volume to the backend host
and mount it at a path such as `/var/lib/letty`. The host can be any Python/container service that
keeps that disk attached across restarts and deployments.

Configure these backend variables in the host's secret/environment settings:

| Variable | Production value |
| --- | --- |
| `LETTY_ENVIRONMENT` | `production` |
| `LETTY_DATABASE_URL` | A managed PostgreSQL connection string |
| `LETTY_QUEUE_MODE` | `inline` for the simplest setup; use `rq` only with a separate worker and Redis |
| `LETTY_TMDB_API_KEY` or `LETTY_TMDB_BEARER_TOKEN` | Server-side TMDB credential |
| `LETTY_CORS_ORIGINS` | Comma-separated exact frontend origins, including the production custom domain |
| `LETTY_ARTIFACT_STORE` | `filesystem` |
| `LETTY_ARTIFACT_DIR` | Persistent-volume path, for example `/var/lib/letty/artifacts` |

Do not put the TMDB credential in `NEXT_PUBLIC_*` variables; those are included in browser code.
The frontend API URL is public and must be set at build time.

## Initialize recommendation artifacts once

The backend needs a TMDB catalogue and a MovieLens-derived reliability curve. These are versioned
server-side artifacts, not a model file used by the browser. Browser cache storage cannot supply
files to the FastAPI service, so the browser should not download or own these artifacts.

Build the initial artifacts once from the backend project directory, with the persistent volume
mounted at `/var/lib/letty` and the TMDB credential available:

```bash
mkdir -p .data
python -c 'from urllib.request import urlretrieve; urlretrieve("https://files.grouplens.org/datasets/movielens/ml-latest-small.zip", ".data/ml-latest-small.zip")'
python -m zipfile -e .data/ml-latest-small.zip .data
export LETTY_ARTIFACT_STORE=filesystem
export LETTY_ARTIFACT_DIR=/var/lib/letty/artifacts
export LETTY_TMDB_API_KEY=your-tmdb-key
uv run python -m letty.artifact_setup --movielens-dir .data/ml-latest-small
```

The setup command writes the catalogue and reliability curve to the mounted volume. The API reads
them from that same path after restarts; Netlify visitors do not download or cache them. MovieLens
Latest Small is for development and initial hosting setup, not a production calibration source.
Use a properly licensed production source before serving a public recommendation service. Add
`--with-svdpp` only if the deployment needs the optional SVD++ artifact.

Refresh the TMDB catalogue before its configured expiry using a scheduled backend task:

```bash
uv run python -m letty.tmdb_cache
```

Run this task from the backend project directory on the backend host so it can read and update the
persistent artifact directory. Keep the TMDB cache lifetime within the documented 180-day limit.

## Storage and previews

Do not use SQLite or the container's writable layer for production sessions or artifacts. Use
managed PostgreSQL and the attached persistent volume. Keep Preview deployments pointed at separate
databases and separate volume paths so they cannot change production sessions or artifacts.
