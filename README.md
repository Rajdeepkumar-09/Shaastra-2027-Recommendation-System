# Shaastra 2027 Hybrid Constraint-Aware Recommendation System

Sub-50ms, PII-safe 3-stage recommendation microservice (`Retrieval -> Adaptive Hybrid Scoring -> Hard-Constraint Re-ranking & Upsell`) for Shaastra 2027 (January 2–6, 2027, IIT Madras).

## Architecture Overview

```text
raw export (.zip) ──▶ src/etl/anonymize.py (strict allowlist + HMAC-SHA256)
                  ──▶ data/anonymized/ (gitignored)
                  ──▶ src/etl/build_catalog.py + build_interactions.py
                  ──▶ data/processed/{unified_catalog.json, interactions.parquet}
                  ──▶ src/models/build_index.py (BAAI/bge-small-en-v1.5 + faiss-cpu)
                  ──▶ src/models/build_cf.py (weighted cosine co-occurrence CF)
                  ──▶ FastAPI (src/api/main.py):
                        Stage 1: FAISS semantic retrieval (LRU-cached + warmup)
                        Stage 2: Smooth adaptive hybrid scorer (Semantic + CF + Trending)
                        Stage 3: Schedule conflict, deadline, attending_days, IOH crowd/slot/
                                 accessibility, proximity, MMR diversity & deterministic upsell
```

**Core invariants:** Zero raw PII committed/logged; `Conflict Rate == 0%`; `CLOSED` / sold-out / expired Round-1 items never recommended (`CLOSED` items remain CF seeds only); `PENDING` checkouts never treated as owned; `Passport` items never enter FAISS or semantic user vectors; graceful fallback to `fallback_trending.json` on timeout (`>150ms`), Redis outage, or missing artifacts.

---

## 1. Local Setup

### Windows (PowerShell, GPU `cu128` via `uv`)
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env
```

### Linux / CPU-Only Server
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-cpu.txt
cp .env.example .env
# Set DEVICE=cpu (or DEVICE=auto) in .env
```

---

## 2. PII Anonymization (Run Locally Only)

`src/etl/anonymize.py` enforces a strict per-table allowlist, HMAC-SHA256 hashes join keys (`email`, `shaastraID`, `WorkshopPurchase.id`), redacts inline email/phone patterns, and refuses empty/placeholder salts.

```powershell
$env:ANONYMIZE_SALT = [Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Minimum 0 -Maximum 256 }))
.venv\Scripts\python.exe -m src.etl.anonymize --input "C:\path\to\prod_data_export.zip" --output data/anonymized/
```

---

## 3. Full ETL, Index & CF Rebuild

```powershell
.venv\Scripts\python.exe -m src.etl.build_catalog --input data/anonymized --output data/processed/unified_catalog.json
.venv\Scripts\python.exe -m src.etl.build_interactions --input data/anonymized --output data/processed/interactions.parquet
.venv\Scripts\python.exe -m src.models.build_index --catalog data/processed/unified_catalog.json --interactions data/processed/interactions.parquet --artifacts-dir data/artifacts
.venv\Scripts\python.exe -m src.models.build_cf --interactions data/processed/interactions.parquet --catalog data/processed/unified_catalog.json --artifacts-dir data/artifacts
```

*(Once `BAAI/bge-small-en-v1.5` is cached locally, set `HF_HUB_OFFLINE=1` for instant offline startup.)*

---

## 4. Run the FastAPI Server

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `POST /api/v1/recommend/home` — 4 personalized rails (`workshops`, `events`, `ioh_labs`, `upsells`)
- `GET /api/v1/recommend/similar/{item_id}` — cross-vertical pairings (`404` if unknown)
- `POST /api/v1/recommend/itinerary` — conflict-free chronological day planner
- `POST /api/v1/events/log` — non-blocking telemetry (`202 Accepted`)
- `GET /api/v1/health` — liveness & artifact status (`system` tag)

Interactive Swagger docs: `http://127.0.0.1:8000/docs`

---

## 5. Testing, Offline Evaluation & Load Testing

```powershell
# Unit, integration & golden persona tests (Conflict Rate == 0%)
.venv\Scripts\python.exe -m pytest -v

# Offline evaluation (coverage, leakage, LOO HitRate@5 / NDCG@5) -> data/artifacts/eval_report.json
.venv\Scripts\python.exe -m scripts.evaluate

# Locust load test (run against a running server; target p95 < 50ms, 0% errors)
.venv\Scripts\python.exe -m locust -f loadtests/locustfile.py --headless --host http://127.0.0.1:8000 -u 50 -r 10 -t 30s
```

---

## 6. Environment Variables (`.env.example`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `CACHE_BACKEND` | `memory` | `memory` or `redis` (falls back to memory if Redis is unreachable) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `DEVICE` | `cuda` | `auto` (CUDA if available else CPU), `cuda`, or `cpu` |
| `ANONYMIZE_SALT` | *(required locally)* | Secret HMAC-SHA256 salt for anonymization |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-Transformers model ID |
| `ARTIFACTS_DIR` | `data/artifacts` | Precomputed FAISS, CF & fallback JSON directory |
| `RETRIEVAL_TIMEOUT_MS` | `150` | Async route timeout before returning graceful fallback |
| `AB_TEST_ENABLED` | `false` | Sticky 50/50 split (`hybrid` vs `baseline_trending`) |
| `AB_TEST_SALT` | `shaastra27-ab` | Salt for deterministic A/B bucket hashing |
| `HF_HUB_OFFLINE` | *(unset)* | Set to `1` for offline startup after model caching |

---

## 7. WebOps Backend Integration Checklist

- **Hashed IDs only:** Always send HMAC-SHA256 surrogate `user_id` values — never raw emails, phones, or names.
- **Pass live ownership state on every `/recommend/home` & `/recommend/itinerary` call:** Include `registered_item_ids` (confirmed `paid=='t'` + Unstop), `cart_item_ids`, `pending_workshop_ids` (`paymentState=='PENDING'`), `passport_tier_rank`, `pending_passport_type`, `attending_days`, `ioh_selected_slot`, and `is_person_with_disability`.
- **Telemetry (`POST /api/v1/events/log`):** Safe to call fire-and-forget from client/gateway; consider batching high-volume `page_view` beacons on the frontend if traffic spikes, while forwarding `bookmark`/`add_to_cart`/`register` in real time.
- **Redis & live IOH crowd overrides:** Set `CACHE_BACKEND=redis` and `REDIS_URL` in production. Push live crowd updates to keys `ioh_crowd:<item_id>` with values `LOW`, `MODERATE`, `HIGH`, or `VERY_HIGH` (TTL e.g. 5 min).
- **CORS:** Add `CORSMiddleware` restricted to Shaastra frontend origins if browsers call this service directly rather than through the WebOps API gateway.
- **Client-side timeout fallback:** Enforce a `150–250ms` client timeout and fall back to cached trending items from the WebOps backend if the RecSys service is unreachable.
