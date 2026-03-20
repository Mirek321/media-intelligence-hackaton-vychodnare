# Lakmoos Media Intelligence Hackathon Template

Backend template for the Lakmoos Media Intelligence Hackathon.

This repository currently provides a minimal FastAPI service with documented mock endpoints. It is a starting point for the assignment.

## Assignment Summary

The hackathon goal is to build a backend service that collects media content from selected sources and returns useful summaries and insights about what is happening around the world.

Required scope from the assignment:

- Include at least one media source from `CZ`
- Include at least one media source from `DE`
- Include at least one international or world news source
- Expose at least one HTTP endpoint that returns media summaries filtered by `topic`, `country`, and `source`
- Deliver a running backend service or working demo, preferably Dockerized

> NOTE: WATCH OUT FOR LEGAL ISSUES, ALWAYS CHECK IF THE SOURCE CAN BE SCRAPPED FOR COMMERCIAL USE

Not required:

- Frontend
- Authentication or user management

## Current Repository State

The current codebase is a thin FastAPI scaffold with:

- App entrypoint in **src/api/__init__.py**
- Mock API request and response models in **src/api/models/api_models.py**
- Settings in **src/config.py**
- Logging setup in **src/log.py**
- One basic API test in **tests/test_api.py**

Placeholder Endpoints:

- `GET /health`
- `GET /v1/sources`
- `GET /v1/media/summary`
- FastAPI docs at `/docs` in non-production mode

What is not implemented yet:

- Real media source ingestion
- RSS, API, or scraping integrations
- Summary generation
- Topic extraction
- Sentiment or insight generation
- Storage or scheduled processing

## API Endpoints

### `GET /health`

Returns a simple health check response.

Example response:

```json
{
  "status": "ok"
}
```

### `GET /v1/sources`

Returns a placeholder source list.

Example response:

```json
{
  "sources": "Example 1, Example 2, Example 3"
}
```

### `GET /v1/media/summary`

Mock summary endpoint required by the assignment shape. It currently echoes the requested filters.

Query parameters:

- `topic`: topic name or `all`
- `country`: country code such as `CZ`, `DE`, `GLOBAL`, or `all`
- `source`: source slug or `all`
- `limit`: number of items to return, from `1` to `100`

Example request:

```bash
curl "http://localhost:8000/v1/media/summary?topic=technology&country=CZ&source=all&limit=10"
```

Example response:

```json
{
  "topic": "technology",
  "country": "CZ",
  "source": "all",
  "limit": 10
}
```

## Local Setup

1. Install `uv`: https://docs.astral.sh/uv/getting-started/installation/
2. Install project dependencies:

```bash
uv run python scripts/install.py
```

## Run

### Local server

```bash
uv run uvicorn src.api:app --reload
```

### Docker development

```bash
docker compose -f docker-compose.yaml -f docker-compose.dev.yaml up --build
```

### Docker production-style

```bash
docker compose up --build -d
```

## Test

```bash
uv run pytest
```
