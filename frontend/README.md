# Letty frontend

Next.js application for browser-local Letterboxd export parsing and normalized API upload.

## Development

```bash
cp .env.example .env.local
bun install
bun run dev
```

The application listens on `http://localhost:3000`. Set `NEXT_PUBLIC_API_BASE_URL` to the FastAPI
origin, which defaults to `http://localhost:8000`.

## Checks

```bash
bun test
bun run typecheck
bun run lint
bun run build
```

ZIP and CSV parsing use JSZip and PapaParse entirely in the browser. The API receives only
normalized `ratings` and `watched` row objects; watchlist rows, raw ZIP/CSV bytes, and dates are
not sent.
